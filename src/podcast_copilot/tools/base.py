"""Unified Tool protocol, execution context, guardrails, and registry for Podcast Copilot."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from podcast_copilot.config import Settings
from podcast_copilot.workspace import EpisodeWorkspace


class AgentGuardrailError(RuntimeError):
    """Base error raised when an Agent step limit or tool retry limit is exceeded."""


class ToolStepLimitExceededError(AgentGuardrailError):
    """Raised when a tool invocation or agent loop exceeds the configured step limit."""

    def __init__(self, *, step: int, max_steps: int, tool: str | None = None) -> None:
        self.step = step
        self.max_steps = max_steps
        self.tool = tool
        if tool:
            msg = f"Tool '{tool}' cannot run at step {step}: exceeds max_steps limit ({max_steps})."
        else:
            msg = f"Agent reached max_steps limit ({max_steps}) without completing."
        super().__init__(msg)


class ToolRetryLimitExceededError(AgentGuardrailError):
    """Raised when a tool continues failing after exhausting its allowed retry limit."""

    def __init__(
        self,
        *,
        tool: str,
        step: int,
        retries_used: int,
        max_retries: int,
        last_error: str | None = None,
    ) -> None:
        self.tool = tool
        self.step = step
        self.retries_used = retries_used
        self.max_retries = max_retries
        self.last_error = last_error
        detail = f" Last error: {last_error}" if last_error else ""
        super().__init__(
            f"Tool '{tool}' exceeded retry limit ({retries_used}/{max_retries} retries exhausted) "
            f"at step {step}.{detail}"
        )


@dataclass(slots=True)
class ToolContext:
    """Execution context injected into every tool call."""

    workspace: EpisodeWorkspace
    settings: Settings
    step: int = 0
    max_steps: int | None = None
    planned_total_tools: int | None = None
    tool_failure_counts: dict[str, int] = field(default_factory=dict)
    on_progress: Callable[[str], None] | None = None

    def report_progress(self, tool_name: str, message: str) -> None:
        """Emit live sub-step progress to callback and trace.jsonl."""
        self.workspace.append_trace(
            "tool_progress",
            {"step": self.step, "tool": tool_name, "message": message},
        )
        if self.on_progress is not None:
            prefix = f"[Step {self.step}] " if self.step > 0 else ""
            self.on_progress(f"  {prefix}({tool_name}) {message}")

    def check_step_limit(self, tool_name: str | None = None) -> None:
        """Raise ToolStepLimitExceededError if current step exceeds configured max_steps."""
        if self.max_steps is not None and self.step > self.max_steps:
            self.workspace.append_trace(
                "tool_step_limit_exceeded",
                {
                    "tool": tool_name,
                    "step": self.step,
                    "max_steps": self.max_steps,
                },
            )
            raise ToolStepLimitExceededError(
                step=self.step,
                max_steps=self.max_steps,
                tool=tool_name,
            )


class ToolResult(BaseModel):
    """Structured result returned by every tool."""

    ok: bool
    summary: str
    data: dict[str, Any] = Field(default_factory=dict)
    artifacts: dict[str, str] = Field(default_factory=dict)
    error: str | None = None

    def to_llm_content(self) -> str:
        """Serialize into compact JSON suitable for LLM tool responses."""
        return json.dumps(self.model_dump(exclude_none=True), ensure_ascii=False)


class BaseTool(ABC):
    """Base class for all Agent-callable tools."""

    name: str
    description: str
    args_schema: type[BaseModel]

    def to_openai_schema(self) -> dict[str, Any]:
        """Export tool definition in OpenAI function-calling schema format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_schema.model_json_schema(),
            },
        }

    @abstractmethod
    def execute(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        """Run tool logic with validated arguments."""

    def run(self, raw_args: dict[str, Any] | None, ctx: ToolContext) -> ToolResult:
        """Check step guard, validate inputs, execute tool, catch errors, and record trace."""
        ctx.check_step_limit(tool_name=self.name)
        payload = raw_args or {}
        try:
            validated = self.args_schema.model_validate(payload)
        except ValidationError as exc:
            result = ToolResult(
                ok=False,
                summary=f"Invalid arguments for tool '{self.name}'.",
                error=str(exc),
            )
            ctx.workspace.append_trace(
                "tool_call",
                {
                    "step": ctx.step,
                    "tool": self.name,
                    "args": payload,
                    "ok": False,
                    "error": result.error,
                },
            )
            return result

        try:
            result = self.execute(validated, ctx)
        except AgentGuardrailError:
            raise
        except Exception as exc:  # noqa: BLE001
            result = ToolResult(
                ok=False,
                summary=f"Tool '{self.name}' raised an unexpected error.",
                error=f"{type(exc).__name__}: {exc}",
            )

        ctx.workspace.append_trace(
            "tool_call",
            {
                "step": ctx.step,
                "tool": self.name,
                "args": validated.model_dump(mode="json"),
                "ok": result.ok,
                "summary": result.summary,
                "artifacts": result.artifacts,
                "error": result.error,
            },
        )
        return result


class ToolRegistry:
    """Registry storing available tools for the Agent runtime and CLI."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name!r}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool:
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name!r}")
        return self._tools[name]

    def list_tools(self) -> list[BaseTool]:
        return list(self._tools.values())

    def openai_schemas(self) -> list[dict[str, Any]]:
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def invoke(
        self,
        name: str,
        raw_args: dict[str, Any] | None,
        ctx: ToolContext,
        *,
        max_retries: int | None = None,
    ) -> ToolResult:
        """Invoke a registered tool with step-limit checking and consecutive retry enforcement."""
        ctx.check_step_limit(tool_name=name)
        retry_limit = ctx.settings.max_tool_retries if max_retries is None else max_retries

        if name not in self._tools:
            result = ToolResult(
                ok=False,
                summary=f"Unknown tool '{name}'.",
                error=f"Tool '{name}' is not registered.",
            )
            ctx.workspace.append_trace(
                "tool_call",
                {
                    "step": ctx.step,
                    "tool": name,
                    "args": raw_args or {},
                    "ok": False,
                    "error": result.error,
                },
            )
        else:
            result = self._tools[name].run(raw_args, ctx)

        if result.ok:
            ctx.tool_failure_counts[name] = 0
            return result

        failures = ctx.tool_failure_counts.get(name, 0) + 1
        ctx.tool_failure_counts[name] = failures
        retries_used = failures - 1
        if failures > retry_limit:
            last_error = result.error or result.summary
            ctx.workspace.append_trace(
                "tool_retry_limit_exceeded",
                {
                    "step": ctx.step,
                    "tool": name,
                    "failures": failures,
                    "retries_used": retries_used,
                    "max_retries": retry_limit,
                    "last_error": last_error,
                },
            )
            raise ToolRetryLimitExceededError(
                tool=name,
                step=ctx.step,
                retries_used=retries_used,
                max_retries=retry_limit,
                last_error=last_error,
            )

        return result
