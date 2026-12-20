"""Upfront tool-step planning and dynamic plan tracking for Podcast Copilot Agent."""

from __future__ import annotations

import logging
from typing import Any, Literal

from pydantic import BaseModel, Field

from podcast_copilot.agent.llm import BaseLLMClient
from podcast_copilot.memory.profile import PodcastProfile
from podcast_copilot.tools.base import ToolRegistry
from podcast_copilot.workspace import EpisodeWorkspace

logger = logging.getLogger(__name__)


class PlannedToolStep(BaseModel):
    """One planned tool invocation in an episode execution plan."""

    tool: str
    purpose: str
    status: Literal["pending", "completed", "skipped"] = "pending"


class ExecutionPlan(BaseModel):
    """Structured tool-call plan created before entering the ReAct execution loop."""

    steps: list[PlannedToolStep] = Field(default_factory=list)
    source: Literal["llm", "heuristic"] = "heuristic"

    @property
    def active_steps(self) -> list[PlannedToolStep]:
        return [s for s in self.steps if s.status != "skipped"]

    @property
    def total_tools(self) -> int:
        return len(self.active_steps)

    @property
    def completed_tools(self) -> int:
        return sum(1 for s in self.steps if s.status == "completed")

    def next_tool_index(self, tool_name: str) -> int:
        """Return 1-based display index for the tool about to run."""
        active = self.active_steps
        for idx, step in enumerate(active, start=1):
            if step.status == "pending" and step.tool == tool_name:
                return idx
        # Unplanned extra tool or retry of an earlier step
        return min(self.completed_tools + 1, max(1, self.total_tools))

    def mark_completed(self, tool_name: str) -> None:
        """Mark the first matching pending planned step as completed, or append if unplanned."""
        for step in self.steps:
            if step.status == "pending" and step.tool == tool_name:
                step.status = "completed"
                return
        self.steps.append(
            PlannedToolStep(
                tool=tool_name,
                purpose="补充执行工具",
                status="completed",
            )
        )

    def sync_with_inspect_result(
        self,
        *,
        needs_alignment: bool,
        available_tools: set[str],
    ) -> str | None:
        """Dynamically adjust the plan once inspect_audio reveals actual track layout."""
        if not needs_alignment:
            skipped = False
            for step in self.steps:
                if step.tool == "align_tracks" and step.status == "pending":
                    step.status = "skipped"
                    skipped = True
            if skipped:
                return f"探测为单轨，已跳过 `align_tracks`（当前计划共 {self.total_tools} 个工具）"
            return None

        if "align_tracks" in available_tools and not any(
            s.tool == "align_tracks" and s.status != "skipped" for s in self.steps
        ):
            insert_at = 0
            for idx, step in enumerate(self.steps):
                if step.tool == "inspect_audio":
                    insert_at = idx + 1
                    break
            self.steps.insert(
                insert_at,
                PlannedToolStep(tool="align_tracks", purpose="对齐多轨音轨时间偏移"),
            )
            return f"探测需要多轨对齐，已补充 `align_tracks`（当前计划共 {self.total_tools} 个工具）"
        return None

    def format_for_display(self, *, max_steps: int) -> str:
        """Format the upfront plan for human-readable terminal display."""
        active = self.active_steps
        lines = [f"[Plan] 本次任务预计调用 {len(active)} 个工具（安全步数上限 max_steps={max_steps}）："]
        for idx, step in enumerate(active, start=1):
            lines.append(f"  {idx}. {step.tool} — {step.purpose}")
        return "\n".join(lines)

    def format_for_prompt(self) -> str:
        """Format the plan as an actionable checklist inside the Agent prompt."""
        active = self.active_steps
        if not active:
            return "无预设工具清单，请按需调用工具。"
        lines = [f"本次运行已规划 {len(active)} 个工具步骤（请依次完成，全部完成后直接总结退出）："]
        for idx, step in enumerate(active, start=1):
            lines.append(f"{idx}. `{step.tool}`: {step.purpose}")
        return "\n".join(lines)


def build_heuristic_plan(
    *,
    workspace: EpisodeWorkspace,
    instruction: str,
    registry: ToolRegistry,
) -> ExecutionPlan:
    """Deterministic fallback planner based on registered tools, track count, and instruction."""
    available = {t.name for t in registry.list_tools()}
    lower = instruction.lower()
    steps: list[PlannedToolStep] = []

    if "inspect_audio" in available:
        steps.append(PlannedToolStep(tool="inspect_audio", purpose="探测音轨格式与对齐需求"))

    multi_input = len(workspace.manifest.tracks) > 1
    wants_align = multi_input or any(k in lower for k in ("对齐", "align", "偏移", "双轨", "多轨"))
    skip_align = any(k in lower for k in ("不对齐", "无需对齐", "跳过对齐", "skip align"))
    if wants_align and not skip_align and "align_tracks" in available:
        steps.append(PlannedToolStep(tool="align_tracks", purpose="对齐多轨音轨时间偏移"))

    if any(k in lower for k in ("bash", "shell", "目录", "文件列表", "ls ")) and "bash" in available:
        steps.append(PlannedToolStep(tool="bash", purpose="检查工作区文件与辅助命令"))

    skip_denoise = any(k in lower for k in ("不降噪", "无需降噪", "跳过降噪", "skip denoise"))
    if not skip_denoise and "denoise_audio" in available:
        steps.append(PlannedToolStep(tool="denoise_audio", purpose="音频降噪与响度规范化"))

    wants_labels = any(
        k in lower for k in ("标注", "标签", "audacity", "删除", "保留", "edl", "label", "剪辑")
    )
    wants_transcribe = wants_labels or any(
        k in lower for k in ("转写", "逐字稿", "文档", "文字", "transcribe", "transcript")
    )
    if wants_transcribe and "transcribe_audio" in available:
        steps.append(PlannedToolStep(tool="transcribe_audio", purpose="语音转写并生成时间戳逐字稿"))
    if wants_labels and "write_audacity_labels" in available:
        steps.append(
            PlannedToolStep(tool="write_audacity_labels", purpose="分段审听并生成 Audacity 标签")
        )

    # Fallback for custom/minimal registries (e.g. unit tests with a custom tool)
    if not steps:
        for tool in registry.list_tools():
            steps.append(
                PlannedToolStep(
                    tool=tool.name,
                    purpose=(tool.description[:40] if tool.description else f"执行 {tool.name}"),
                )
            )

    return ExecutionPlan(steps=steps, source="heuristic")


def plan_tool_steps(
    *,
    workspace: EpisodeWorkspace,
    instruction: str,
    registry: ToolRegistry,
    llm_client: BaseLLMClient | None = None,
    profile: PodcastProfile | None = None,
) -> ExecutionPlan:
    """Plan upfront which tools (and how many) the Agent loop will invoke."""
    heuristic = build_heuristic_plan(
        workspace=workspace,
        instruction=instruction,
        registry=registry,
    )
    if llm_client is None:
        return heuristic

    available_tools = registry.list_tools()
    available_names = {t.name for t in available_tools}
    tool_catalog = "\n".join(f"- {t.name}: {t.description}" for t in available_tools)
    tracks_summary = (
        "\n".join(
            f"- {t.track_id}: {t.original_path} (speaker={t.speaker_hint or 'unknown'})"
            for t in workspace.manifest.tracks
        )
        or "- (无已登记音轨)"
    )
    profile_hint = profile.name if profile is not None else "通用默认"

    system_prompt = (
        "你是 Podcast Copilot 的任务规划器。在正式执行前，请根据用户指令、输入音轨和可用工具，"
        "规划出本次运行需要调用的有序工具列表。\n"
        "请只返回严格 JSON 对象：\n"
        '{"steps": [{"tool": "工具名", "purpose": "15字以内中文目的"}]}\n'
        "规则：\n"
        "1. tool 必须严格来自可用工具列表，不可编造工具名。\n"
        "2. 若存在音频输入且 `inspect_audio` 可用，第一步应为 `inspect_audio`。\n"
        "3. 单轨音频不要规划 `align_tracks`；多轨音频应规划 `align_tracks`。\n"
        "4. 仅规划完成用户指令所必需的工具，避免冗余调用。"
    )
    user_prompt = (
        f"### 节目档案\n{profile_hint}\n\n"
        f"### 输入音轨（共 {len(workspace.manifest.tracks)} 条）\n{tracks_summary}\n\n"
        f"### 可用工具\n{tool_catalog}\n\n"
        f"### 用户指令\n{instruction}"
    )

    try:
        raw: Any = llm_client.complete_json(system_prompt, user_prompt, temperature=0.0)
    except Exception as exc:  # noqa: BLE001
        logger.debug("LLM planner unavailable, falling back to heuristic plan: %s", exc)
        return heuristic

    items = raw.get("steps") if isinstance(raw, dict) else None
    if not isinstance(items, list) or not items:
        return heuristic

    parsed: list[PlannedToolStep] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("tool", "")).strip()
        purpose = str(item.get("purpose", "")).strip() or f"执行 {name}"
        if name not in available_names:
            continue
        if parsed and parsed[-1].tool == name and name != "bash":
            continue
        parsed.append(PlannedToolStep(tool=name, purpose=purpose[:40]))

    if not parsed:
        return heuristic

    return ExecutionPlan(steps=parsed, source="llm")
