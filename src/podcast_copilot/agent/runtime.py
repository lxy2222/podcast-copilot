"""Main ReAct tool-calling runtime loop with upfront tool planning and guardrails."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from podcast_copilot.agent.compaction import (
    CompactionRecord,
    compact_messages,
    estimate_messages_tokens,
    is_context_overflow_error,
)
from podcast_copilot.agent.llm import BaseLLMClient, OpenAICompatibleLLMClient
from podcast_copilot.agent.planner import ExecutionPlan, PlannedToolStep, plan_tool_steps
from podcast_copilot.agent.prompts import build_system_prompt
from podcast_copilot.config import Settings
from podcast_copilot.memory.profile import PodcastProfile
from podcast_copilot.providers.asr import ASRProvider
from podcast_copilot.tools.align import AlignTracksTool
from podcast_copilot.tools.audacity import WriteAudacityLabelsTool
from podcast_copilot.tools.base import (
    AgentGuardrailError,
    ToolContext,
    ToolRegistry,
    ToolRetryLimitExceededError,
    ToolStepLimitExceededError,
)
from podcast_copilot.tools.bash import BashTool
from podcast_copilot.tools.denoise import DenoiseAudioTool
from podcast_copilot.tools.inspect import InspectAudioTool
from podcast_copilot.tools.transcribe import TranscribeAudioTool
from podcast_copilot.workspace import EpisodeWorkspace

__all__ = [
    "AgentGuardrailError",
    "AgentRunResult",
    "ExecutionPlan",
    "PlannedToolStep",
    "PodcastCopilotAgent",
    "ToolCallRecord",
    "ToolRetryLimitExceededError",
    "ToolStepLimitExceededError",
    "build_default_registry",
]


class ToolCallRecord(BaseModel):
    """Audit record of one tool invocation during an Agent run."""

    step: int
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    summary: str
    retry_count: int = 0


class AgentRunResult(BaseModel):
    """Structured summary produced when an Agent run finishes."""

    episode_id: str
    workspace_dir: str
    final_message: str
    steps: int
    completed_cleanly: bool
    error: str | None = None
    planned_tool_count: int = 0
    planned_tools: list[PlannedToolStep] = Field(default_factory=list)
    compaction_count: int = 0
    compactions: list[CompactionRecord] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)
    inputs_unmodified: bool = True


def build_default_registry(
    *,
    llm_client: BaseLLMClient | None = None,
    asr_provider: ASRProvider | None = None,
    profile: PodcastProfile | None = None,
) -> ToolRegistry:
    """Create the default Phase 1 tool registry."""
    registry = ToolRegistry()
    registry.register(InspectAudioTool())
    registry.register(AlignTracksTool())
    registry.register(DenoiseAudioTool())
    registry.register(TranscribeAudioTool(provider=asr_provider))
    registry.register(WriteAudacityLabelsTool(llm_client=llm_client, profile=profile))
    registry.register(BashTool())
    return registry


class PodcastCopilotAgent:
    """Plan-then-Run ReAct tool-calling Agent with step & tool-retry guardrails."""

    def __init__(
        self,
        *,
        settings: Settings,
        llm_client: BaseLLMClient | None = None,
        asr_provider: ASRProvider | None = None,
        profile: PodcastProfile | None = None,
        registry: ToolRegistry | None = None,
    ) -> None:
        self.settings = settings
        self.llm_client = llm_client or OpenAICompatibleLLMClient.from_settings(settings)
        self.profile = profile
        self.registry = registry or build_default_registry(
            llm_client=self.llm_client,
            asr_provider=asr_provider,
            profile=profile,
        )

    def _persist_summary(
        self,
        *,
        workspace: EpisodeWorkspace,
        final_message: str,
        steps_used: int,
        completed_cleanly: bool,
        plan: ExecutionPlan,
        compactions: list[CompactionRecord],
        executed_calls: list[ToolCallRecord],
        error: str | None = None,
    ) -> AgentRunResult:
        inputs_ok = workspace.verify_inputs_unmodified()
        result = AgentRunResult(
            episode_id=workspace.episode_id,
            workspace_dir=str(workspace.root_dir),
            final_message=final_message,
            steps=steps_used,
            completed_cleanly=completed_cleanly,
            error=error,
            planned_tool_count=plan.total_tools,
            planned_tools=list(plan.steps),
            compaction_count=len(compactions),
            compactions=compactions,
            tool_calls=executed_calls,
            artifacts=dict(workspace.manifest.artifacts),
            inputs_unmodified=inputs_ok,
        )
        summary_path = workspace.artifact_path("run_summary.json")
        summary_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        workspace.register_artifact("run_summary", summary_path)
        result.artifacts = dict(workspace.manifest.artifacts)
        return result

    def run(
        self,
        *,
        workspace: EpisodeWorkspace,
        instruction: str,
        max_steps: int | None = None,
        max_tool_retries: int | None = None,
        max_context_tokens: int | None = None,
        on_event: Callable[[str], None] | None = None,
    ) -> AgentRunResult:
        """Plan required tools upfront, then execute the ReAct loop with step & retry guardrails."""
        step_limit = max_steps if max_steps is not None else self.settings.max_agent_steps
        retry_limit = (
            max_tool_retries if max_tool_retries is not None else self.settings.max_tool_retries
        )
        context_budget = max_context_tokens or self.settings.context_max_tokens
        compact_threshold = max(300, round(context_budget * self.settings.compact_threshold_ratio))
        compact_target = max(200, round(context_budget * 0.50))

        # Phase 0: Upfront tool-step planning so the user knows exact tool count before execution
        plan = plan_tool_steps(
            workspace=workspace,
            instruction=instruction,
            registry=self.registry,
            llm_client=self.llm_client,
            profile=self.profile,
        )
        workspace.append_trace(
            "plan_created",
            {
                "source": plan.source,
                "planned_tool_count": plan.total_tools,
                "steps": [s.model_dump() for s in plan.steps],
            },
        )
        if on_event:
            on_event(plan.format_for_display(max_steps=step_limit))

        ctx = ToolContext(
            workspace=workspace,
            settings=self.settings,
            step=0,
            max_steps=step_limit,
            planned_total_tools=plan.total_tools,
            on_progress=on_event,
        )

        system_prompt = build_system_prompt(
            workspace=workspace,
            profile=self.profile,
            plan_summary=plan.format_for_prompt(),
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": instruction},
        ]
        tools_schema = self.registry.openai_schemas()
        available_tool_names = {t.name for t in self.registry.list_tools()}
        executed_calls: list[ToolCallRecord] = []
        compactions: list[CompactionRecord] = []
        last_reported_prompt_tokens = 0

        final_message = ""
        completed_cleanly = False
        steps_used = 0

        workspace.append_trace(
            "agent_started",
            {
                "instruction": instruction,
                "profile_id": self.profile.id if self.profile else None,
                "planned_tool_count": plan.total_tools,
                "max_steps": step_limit,
                "max_tool_retries": retry_limit,
                "context_max_tokens": context_budget,
                "compact_threshold_tokens": compact_threshold,
            },
        )

        for step in range(1, step_limit + 1):
            steps_used = step
            ctx.step = step
            ctx.planned_total_tools = plan.total_tools

            # Proactive context compaction when estimated or API-reported tokens hit threshold
            est_tokens = max(estimate_messages_tokens(messages), last_reported_prompt_tokens)
            if est_tokens >= compact_threshold:
                messages, rec = compact_messages(
                    messages,
                    target_tokens=compact_target,
                    keep_recent_messages=self.settings.compact_keep_recent_messages,
                    llm_client=self.llm_client,
                    trigger="threshold",
                )
                if rec is not None:
                    compactions.append(rec)
                    last_reported_prompt_tokens = 0
                    workspace.append_trace("context_compacted", rec.model_dump())
                    if on_event:
                        on_event(
                            f"[Step {step}] Compacted context ({rec.strategy}): "
                            f"{rec.before_tokens} -> {rec.after_tokens} tokens "
                            f"({rec.messages_before} -> {rec.messages_after} msgs)"
                        )

            if on_event:
                if plan.total_tools > 0 and plan.completed_tools >= plan.total_tools:
                    on_event(
                        f"[Plan {plan.completed_tools}/{plan.total_tools} | Step {step}] "
                        "Generating final summary..."
                    )
                else:
                    on_event(
                        f"[Plan {plan.completed_tools}/{plan.total_tools} | Step {step}] Thinking..."
                    )

            # Call LLM with automatic reactive compaction retry on context-overflow errors
            resp = None
            for attempt in range(3):
                try:
                    resp = self.llm_client.chat(messages, tools=tools_schema)
                    break
                except Exception as exc:
                    if attempt < 2 and is_context_overflow_error(exc):
                        messages, rec = compact_messages(
                            messages,
                            target_tokens=compact_target,
                            keep_recent_messages=max(2, self.settings.compact_keep_recent_messages // 2),
                            llm_client=self.llm_client,
                            trigger="overflow_retry",
                            force_summarize=True,
                        )
                        if rec is not None:
                            compactions.append(rec)
                            last_reported_prompt_tokens = 0
                            workspace.append_trace("context_compacted", rec.model_dump())
                            if on_event:
                                on_event(
                                    f"[Step {step}] Overflow recovery compacted context ({rec.strategy}): "
                                    f"{rec.before_tokens} -> {rec.after_tokens} tokens; retrying..."
                                )
                            continue
                    raise
            assert resp is not None

            if resp.usage.get("prompt_tokens"):
                last_reported_prompt_tokens = int(resp.usage["prompt_tokens"])

            workspace.append_trace(
                "llm_turn",
                {
                    "step": step,
                    "finish_reason": resp.finish_reason,
                    "tool_call_count": len(resp.tool_calls),
                    "usage": resp.usage,
                },
            )

            if not resp.tool_calls:
                final_message = (resp.content or "").strip() or "任务已执行完成。"
                completed_cleanly = True
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": resp.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in resp.tool_calls
                    ],
                }
            )

            for tc in resp.tool_calls:
                prior_failures = ctx.tool_failure_counts.get(tc.name, 0)
                tool_idx = plan.next_tool_index(tc.name)
                if on_event:
                    retry_label = (
                        f" (retry {prior_failures}/{retry_limit})" if prior_failures > 0 else ""
                    )
                    on_event(
                        f"[Tool {tool_idx}/{plan.total_tools} | Step {step}] "
                        f"Calling `{tc.name}`{retry_label}..."
                    )

                try:
                    tool_res = self.registry.invoke(
                        tc.name,
                        tc.arguments,
                        ctx,
                        max_retries=retry_limit,
                    )
                except ToolRetryLimitExceededError as exc:
                    executed_calls.append(
                        ToolCallRecord(
                            step=step,
                            tool=tc.name,
                            arguments=tc.arguments,
                            ok=False,
                            summary=str(exc),
                            retry_count=prior_failures,
                        )
                    )
                    if on_event:
                        on_event(f"[Step {step}] ERROR: {exc}")
                    self._persist_summary(
                        workspace=workspace,
                        final_message=str(exc),
                        steps_used=steps_used,
                        completed_cleanly=False,
                        plan=plan,
                        compactions=compactions,
                        executed_calls=executed_calls,
                        error=str(exc),
                    )
                    workspace.append_trace(
                        "agent_failed",
                        {
                            "step": step,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "tool": exc.tool,
                            "retries_used": exc.retries_used,
                            "max_retries": exc.max_retries,
                        },
                    )
                    raise
                except ToolStepLimitExceededError as exc:
                    if on_event:
                        on_event(f"[Step {step}] ERROR: {exc}")
                    self._persist_summary(
                        workspace=workspace,
                        final_message=str(exc),
                        steps_used=steps_used,
                        completed_cleanly=False,
                        plan=plan,
                        compactions=compactions,
                        executed_calls=executed_calls,
                        error=str(exc),
                    )
                    workspace.append_trace(
                        "agent_failed",
                        {
                            "step": step,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "tool": exc.tool,
                            "max_steps": exc.max_steps,
                        },
                    )
                    raise

                executed_calls.append(
                    ToolCallRecord(
                        step=step,
                        tool=tc.name,
                        arguments=tc.arguments,
                        ok=tool_res.ok,
                        summary=tool_res.summary,
                        retry_count=prior_failures,
                    )
                )
                if tool_res.ok:
                    plan.mark_completed(tc.name)
                    if on_event:
                        on_event(
                            f"[Tool {plan.completed_tools}/{plan.total_tools} | Step {step}] "
                            f"`{tc.name}` -> OK: {tool_res.summary}"
                        )
                    # Dynamically update plan once inspect_audio detects real track layout
                    if tc.name == "inspect_audio" and "needs_alignment" in tool_res.data:
                        update_note = plan.sync_with_inspect_result(
                            needs_alignment=bool(tool_res.data["needs_alignment"]),
                            available_tools=available_tool_names,
                        )
                        ctx.planned_total_tools = plan.total_tools
                        if update_note:
                            workspace.append_trace(
                                "plan_updated",
                                {
                                    "step": step,
                                    "note": update_note,
                                    "planned_tool_count": plan.total_tools,
                                    "steps": [s.model_dump() for s in plan.steps],
                                },
                            )
                            if on_event:
                                on_event(f"[Plan updated] {update_note}")
                else:
                    retries_used = ctx.tool_failure_counts.get(tc.name, 1) - 1
                    retries_left = max(0, retry_limit - retries_used)
                    if on_event:
                        on_event(
                            f"[Tool {tool_idx}/{plan.total_tools} | Step {step}] "
                            f"`{tc.name}` -> ERR (retries remaining: {retries_left}/{retry_limit}): "
                            f"{tool_res.summary}"
                        )

                tool_payload = tool_res.to_llm_content()
                if not tool_res.ok:
                    retries_used = ctx.tool_failure_counts.get(tc.name, 1) - 1
                    retries_left = max(0, retry_limit - retries_used)
                    payload_obj = json.loads(tool_payload)
                    payload_obj["step"] = step
                    payload_obj["retries_remaining"] = retries_left
                    payload_obj["max_retries"] = retry_limit
                    tool_payload = json.dumps(payload_obj, ensure_ascii=False)

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_payload,
                    }
                )
        else:
            step_exc = ToolStepLimitExceededError(step=step_limit, max_steps=step_limit)
            if on_event:
                on_event(f"[Step {step_limit}] ERROR: {step_exc}")
            self._persist_summary(
                workspace=workspace,
                final_message=str(step_exc),
                steps_used=steps_used,
                completed_cleanly=False,
                plan=plan,
                compactions=compactions,
                executed_calls=executed_calls,
                error=str(step_exc),
            )
            workspace.append_trace(
                "agent_failed",
                {
                    "step": step_limit,
                    "error_type": type(step_exc).__name__,
                    "error": str(step_exc),
                    "max_steps": step_limit,
                },
            )
            raise step_exc

        result = self._persist_summary(
            workspace=workspace,
            final_message=final_message,
            steps_used=steps_used,
            completed_cleanly=completed_cleanly,
            plan=plan,
            compactions=compactions,
            executed_calls=executed_calls,
        )
        workspace.append_trace(
            "agent_finished",
            {
                "steps": steps_used,
                "planned_tool_count": plan.total_tools,
                "completed_cleanly": completed_cleanly,
                "tool_calls": len(executed_calls),
                "inputs_unmodified": result.inputs_unmodified,
            },
        )
        return result
