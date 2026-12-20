"""End-to-end ReAct Agent runtime tests for single-track and multi-track workflows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from podcast_copilot.agent.llm import BaseLLMClient, LLMResponse, LLMToolCall
from podcast_copilot.agent.runtime import (
    PodcastCopilotAgent,
    ToolRetryLimitExceededError,
    ToolStepLimitExceededError,
)
from podcast_copilot.config import Settings
from podcast_copilot.providers.asr import ASRProvider, TranscriptSegment
from podcast_copilot.tools.base import BaseTool, ToolContext, ToolRegistry, ToolResult
from podcast_copilot.workspace import EpisodeWorkspace
from tests.audio_helpers import make_offset_multitrack_pair, make_speech_burst, write_wav


class _ScriptedLLM(BaseLLMClient):
    """Deterministic LLM double returning a scripted sequence of tool calls + JSON responses."""

    def __init__(self, turns: list[LLMResponse], json_response: dict[str, Any] | None = None) -> None:
        self._turns = list(turns)
        self._json_response = json_response or {"segments": []}

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        _ = (messages, temperature)
        if tools is None:
            return LLMResponse(content=json.dumps(self._json_response, ensure_ascii=False))
        assert self._turns, "ScriptedLLM ran out of scripted turns"
        return self._turns.pop(0)


class _StubASR(ASRProvider):
    provider_name = "stub"
    model_name = "stub-1"

    def transcribe_chunk(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
    ) -> list[TranscriptSegment]:
        _ = (audio_path, language)
        return [
            TranscriptSegment(id=0, start_sec=0.0, end_sec=2.0, speaker="小宇", text="喂喂试音测试"),
            TranscriptSegment(id=1, start_sec=2.2, end_sec=6.5, speaker="储储", text="今天聊 AI 裁员下半场"),
        ]


def test_agent_single_track_skips_alignment(tmp_path: Path) -> None:
    sr = 16000
    solo = write_wav(tmp_path / "solo.wav", make_speech_burst(2.0, sample_rate=sr, seed=1), sr)
    ws = EpisodeWorkspace.create(tmp_path / "ws", episode_id="ep_agent_single")
    ws.register_input_track(solo, speaker_hint="solo")

    llm = _ScriptedLLM(
        turns=[
            LLMResponse(tool_calls=[LLMToolCall(id="c1", name="inspect_audio", arguments={})]),
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="c2", name="denoise_audio", arguments={"level": "gentle"})
                ]
            ),
            LLMResponse(content="单轨音频已跳过对齐并完成轻度降噪。"),
        ]
    )
    agent = PodcastCopilotAgent(
        settings=Settings(_env_file=None),
        llm_client=llm,
        asr_provider=_StubASR(),
    )
    result = agent.run(workspace=ws, instruction="请帮我轻度降噪")
    assert result.completed_cleanly is True
    assert result.planned_tool_count == 2
    assert [tc.tool for tc in result.tool_calls] == ["inspect_audio", "denoise_audio"]
    assert result.inputs_unmodified is True
    assert "run_summary" in result.artifacts


def test_agent_multi_track_full_pipeline_with_audacity_labels(tmp_path: Path) -> None:
    sr = 16000
    ref_sig, tgt_sig = make_offset_multitrack_pair(shift_sec=1.2, duration_sec=6.5, sample_rate=sr)
    a = write_wav(tmp_path / "xiaoyu.wav", ref_sig, sr)
    b = write_wav(tmp_path / "chuchu.wav", tgt_sig, sr)

    ws = EpisodeWorkspace.create(tmp_path / "ws", episode_id="ep_agent_multi")
    ws.register_input_track(a, speaker_hint="小宇")
    ws.register_input_track(b, speaker_hint="储储")

    llm = _ScriptedLLM(
        turns=[
            LLMResponse(tool_calls=[LLMToolCall(id="c1", name="inspect_audio", arguments={})]),
            LLMResponse(tool_calls=[LLMToolCall(id="c2", name="align_tracks", arguments={})]),
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="c3", name="denoise_audio", arguments={"level": "gentle"})
                ]
            ),
            LLMResponse(
                tool_calls=[
                    LLMToolCall(id="c4", name="transcribe_audio", arguments={"mode": "mixed"})
                ]
            ),
            LLMResponse(
                tool_calls=[
                    LLMToolCall(
                        id="c5",
                        name="write_audacity_labels",
                        arguments={"auto_analyze": True, "instruction": "标出试音删除"},
                    )
                ]
            ),
            LLMResponse(content="双轨对齐、降噪、转写和 Audacity 标注已全部完成。"),
        ],
        json_response={
            "segments": [
                {
                    "start_sec": 0.0,
                    "end_sec": 2.0,
                    "action": "DEL",
                    "reason": "开场试音",
                    "confidence": 0.95,
                }
            ]
        },
    )
    agent = PodcastCopilotAgent(
        settings=Settings(_env_file=None),
        llm_client=llm,
        asr_provider=_StubASR(),
    )
    result = agent.run(workspace=ws, instruction="对齐、降噪，并帮我生成 Audacity 删除/保留标签")

    assert result.completed_cleanly is True
    assert result.planned_tool_count == 5
    assert [tc.tool for tc in result.tool_calls] == [
        "inspect_audio",
        "align_tracks",
        "denoise_audio",
        "transcribe_audio",
        "write_audacity_labels",
    ]
    assert all(tc.ok for tc in result.tool_calls)
    assert result.inputs_unmodified is True
    assert "audacity_labels" in result.artifacts
    assert "edl_json" in result.artifacts
    assert "aligned_preview_mix" in result.artifacts
    labels_path = Path(result.workspace_dir) / result.artifacts["audacity_labels"]
    assert "[DEL] 开场试音" in labels_path.read_text(encoding="utf-8")


class _EmptyArgs(BaseModel):
    pass


class _FlakyTool(BaseTool):
    name = "flaky_tool"
    description = "Fails a fixed number of times, recording ctx.step on every call."
    args_schema = _EmptyArgs

    def __init__(self, fail_times: int) -> None:
        self.fail_times = fail_times
        self.seen_steps: list[int] = []

    def execute(self, args: BaseModel, ctx: ToolContext) -> ToolResult:
        _ = args
        self.seen_steps.append(ctx.step)
        if len(self.seen_steps) <= self.fail_times:
            return ToolResult(
                ok=False,
                summary=f"transient failure #{len(self.seen_steps)}",
                error=f"boom #{len(self.seen_steps)} at step {ctx.step}",
            )
        return ToolResult(ok=True, summary=f"recovered at step {ctx.step}")


def test_tool_invocation_checks_step_limit(tmp_path: Path) -> None:
    ws = EpisodeWorkspace.create(tmp_path / "ws", episode_id="ep_step_check")
    reg = ToolRegistry()
    flaky = _FlakyTool(fail_times=0)
    reg.register(flaky)

    ctx = ToolContext(workspace=ws, settings=Settings(_env_file=None), step=4, max_steps=3)
    with pytest.raises(ToolStepLimitExceededError) as exc_info:
        reg.invoke("flaky_tool", {}, ctx)

    assert exc_info.value.step == 4
    assert exc_info.value.max_steps == 3
    assert flaky.seen_steps == []


def test_agent_tool_retry_recovers_within_three_retries(tmp_path: Path) -> None:
    ws = EpisodeWorkspace.create(tmp_path / "ws", episode_id="ep_retry_ok")
    reg = ToolRegistry()
    # Initial call fails + 2 retries fail + 3rd retry (4th call) succeeds
    flaky = _FlakyTool(fail_times=3)
    reg.register(flaky)

    llm = _ScriptedLLM(
        turns=[
            LLMResponse(tool_calls=[LLMToolCall(id="c1", name="flaky_tool", arguments={})]),
            LLMResponse(tool_calls=[LLMToolCall(id="c2", name="flaky_tool", arguments={})]),
            LLMResponse(tool_calls=[LLMToolCall(id="c3", name="flaky_tool", arguments={})]),
            LLMResponse(tool_calls=[LLMToolCall(id="c4", name="flaky_tool", arguments={})]),
            LLMResponse(content="第 3 次重试后恢复成功。"),
        ]
    )
    agent = PodcastCopilotAgent(
        settings=Settings(_env_file=None, max_tool_retries=3),
        llm_client=llm,
        registry=reg,
    )
    result = agent.run(workspace=ws, instruction="执行 flaky_tool")
    assert result.completed_cleanly is True
    assert flaky.seen_steps == [1, 2, 3, 4]
    assert [tc.retry_count for tc in result.tool_calls] == [0, 1, 2, 3]
    assert result.tool_calls[-1].ok is True


def test_agent_raises_when_tool_exceeds_three_retries(tmp_path: Path) -> None:
    ws = EpisodeWorkspace.create(tmp_path / "ws", episode_id="ep_retry_exceeded")
    reg = ToolRegistry()
    # Always fails -> initial call + 3 retries = 4th failure raises ToolRetryLimitExceededError
    flaky = _FlakyTool(fail_times=10)
    reg.register(flaky)

    llm = _ScriptedLLM(
        turns=[
            LLMResponse(tool_calls=[LLMToolCall(id="c1", name="flaky_tool", arguments={})]),
            LLMResponse(tool_calls=[LLMToolCall(id="c2", name="flaky_tool", arguments={})]),
            LLMResponse(tool_calls=[LLMToolCall(id="c3", name="flaky_tool", arguments={})]),
            LLMResponse(tool_calls=[LLMToolCall(id="c4", name="flaky_tool", arguments={})]),
        ]
    )
    agent = PodcastCopilotAgent(
        settings=Settings(_env_file=None, max_tool_retries=3),
        llm_client=llm,
        registry=reg,
    )
    with pytest.raises(ToolRetryLimitExceededError) as exc_info:
        agent.run(workspace=ws, instruction="执行 flaky_tool")

    assert exc_info.value.tool == "flaky_tool"
    assert exc_info.value.retries_used == 3
    assert exc_info.value.max_retries == 3
    assert exc_info.value.step == 4
    assert flaky.seen_steps == [1, 2, 3, 4]

    summary = json.loads((ws.artifacts_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["completed_cleanly"] is False
    assert "exceeded retry limit" in summary["error"]

    trace_events = [
        json.loads(line)["event"]
        for line in ws.trace_path.read_text(encoding="utf-8").splitlines()
    ]
    assert "tool_retry_limit_exceeded" in trace_events
    assert "agent_failed" in trace_events


def test_agent_raises_when_max_steps_exceeded(tmp_path: Path) -> None:
    ws = EpisodeWorkspace.create(tmp_path / "ws", episode_id="ep_step_exceeded")
    reg = ToolRegistry()
    flaky = _FlakyTool(fail_times=0)
    reg.register(flaky)

    llm = _ScriptedLLM(
        turns=[
            LLMResponse(tool_calls=[LLMToolCall(id="c1", name="flaky_tool", arguments={})]),
            LLMResponse(tool_calls=[LLMToolCall(id="c2", name="flaky_tool", arguments={})]),
        ]
    )
    agent = PodcastCopilotAgent(
        settings=Settings(_env_file=None),
        llm_client=llm,
        registry=reg,
    )
    with pytest.raises(ToolStepLimitExceededError) as exc_info:
        agent.run(workspace=ws, instruction="循环执行", max_steps=2)

    assert exc_info.value.max_steps == 2
    trace_events = [
        json.loads(line)["event"]
        for line in ws.trace_path.read_text(encoding="utf-8").splitlines()
    ]
    assert "agent_failed" in trace_events


def test_agent_upfront_plan_events_and_dynamic_update(tmp_path: Path) -> None:
    sr = 16000
    solo = write_wav(tmp_path / "solo.wav", make_speech_burst(1.5, sample_rate=sr, seed=9), sr)
    ws = EpisodeWorkspace.create(tmp_path / "ws", episode_id="ep_plan_dynamic")
    ws.register_input_track(solo, speaker_hint="solo")

    # LLM planner initially includes align_tracks (plus a bogus tool name that must be filtered),
    # then inspect_audio discovers it's single_track -> plan updates dynamically from 3 -> 2 tools!
    class _PlannerAndRunLLM(BaseLLMClient):
        def __init__(self) -> None:
            self.turns = [
                LLMResponse(tool_calls=[LLMToolCall(id="c1", name="inspect_audio", arguments={})]),
                LLMResponse(tool_calls=[LLMToolCall(id="c2", name="denoise_audio", arguments={"level": "gentle"})]),
                LLMResponse(content="单轨降噪完成。"),
            ]

        def chat(
            self,
            messages: list[dict[str, Any]],
            *,
            tools: list[dict[str, Any]] | None = None,
            temperature: float = 0.2,
        ) -> LLMResponse:
            _ = (messages, temperature)
            if tools is None:
                return LLMResponse(
                    content=json.dumps(
                        {
                            "steps": [
                                {"tool": "inspect_audio", "purpose": "探测音频轨道"},
                                {"tool": "align_tracks", "purpose": "对齐音轨"},
                                {"tool": "nonexistent_tool", "purpose": "应被过滤"},
                                {"tool": "denoise_audio", "purpose": "轻度降噪"},
                            ]
                        },
                        ensure_ascii=False,
                    )
                )
            return self.turns.pop(0)

    events: list[str] = []
    agent = PodcastCopilotAgent(
        settings=Settings(_env_file=None),
        llm_client=_PlannerAndRunLLM(),
    )
    res = agent.run(
        workspace=ws,
        instruction="请帮我对齐并轻度降噪",
        on_event=events.append,
    )
    assert res.completed_cleanly is True
    # Started with 3 valid planned tools, skipped align_tracks after inspect_audio -> final 2
    assert res.planned_tool_count == 2
    assert any("[Plan] 本次任务预计调用 3 个工具" in e for e in events)
    assert any("[Plan updated]" in e and "align_tracks" in e for e in events)
    assert any("[Tool 2/2 | Step 2]" in e for e in events)
    assert not any("/20]" in e for e in events)

    trace_events = [
        json.loads(line)["event"]
        for line in ws.trace_path.read_text(encoding="utf-8").splitlines()
    ]
    assert "plan_created" in trace_events
    assert "plan_updated" in trace_events


