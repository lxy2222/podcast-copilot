"""Unit tests for token estimation, two-stage compaction, and overflow retry recovery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from podcast_copilot.agent.compaction import (
    compact_messages,
    estimate_messages_tokens,
    estimate_text_tokens,
    is_context_overflow_error,
)
from podcast_copilot.agent.llm import BaseLLMClient, LLMResponse, LLMToolCall
from podcast_copilot.agent.runtime import PodcastCopilotAgent
from podcast_copilot.config import Settings
from podcast_copilot.workspace import EpisodeWorkspace
from tests.audio_helpers import make_speech_burst, write_wav


class _SummaryLLM(BaseLLMClient):
    def __init__(self, *, fail_summary: bool = False) -> None:
        self.fail_summary = fail_summary

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        _ = (messages, tools, temperature)
        if self.fail_summary:
            raise RuntimeError("summarizer temporary error")
        return LLMResponse(content="已完成 inspect_audio（单轨）与 bash 检查，产物路径已记录。")


def _build_verbose_history() -> list[dict[str, Any]]:
    big_blob = "冗余日志内容" * 600
    return [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "帮我处理这期单轨音频"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "inspect_audio", "arguments": "{}"}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "t1",
            "content": json.dumps(
                {
                    "ok": True,
                    "summary": "Detected single-track audio.",
                    "data": {"track_mode": "single_track", "stdout": big_blob},
                    "artifacts": {"inspect_report": "/ws/artifacts/inspect_report.json"},
                },
                ensure_ascii=False,
            ),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "t2", "type": "function", "function": {"name": "bash", "arguments": '{"command":"ls"}'}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "t2",
            "content": json.dumps({"ok": True, "summary": "Listed files.", "data": {"stdout": big_blob}}, ensure_ascii=False),
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "t3", "type": "function", "function": {"name": "denoise_audio", "arguments": "{}"}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "t3",
            "content": json.dumps({"ok": True, "summary": "Denoised track cleanly."}, ensure_ascii=False),
        },
    ]


def test_token_estimation_and_overflow_detection() -> None:
    assert estimate_text_tokens("你好播客") >= 4
    assert estimate_text_tokens("hello world " * 20) > 40
    assert is_context_overflow_error(RuntimeError("Error code: 400 - maximum context length exceeded")) is True
    assert is_context_overflow_error(RuntimeError("Connection reset by peer")) is False


def test_stage1_tool_pruning_and_stage2_llm_summary_preserve_valid_tool_pairs() -> None:
    history = _build_verbose_history()
    before = estimate_messages_tokens(history)
    assert before > 4000

    # Stage 1 alone suffices when target is moderate
    pruned, rec1 = compact_messages(
        history,
        target_tokens=1500,
        keep_recent_messages=2,
        llm_client=_SummaryLLM(),
    )
    assert rec1 is not None
    assert rec1.strategy == "tool_prune"
    assert rec1.after_tokens < rec1.before_tokens
    assert "Detected single-track audio." in pruned[3]["content"]

    # Stage 2 collapses older turns into summary while keeping valid assistant+tool tail pairing
    summarized, rec2 = compact_messages(
        history,
        target_tokens=200,
        keep_recent_messages=2,
        llm_client=_SummaryLLM(),
        force_summarize=True,
    )
    assert rec2 is not None
    assert rec2.strategy == "llm_summary"
    assert rec2.after_tokens < before
    assert summarized[0]["role"] == "system"
    assert summarized[1]["role"] == "user"
    assert "工作记忆检查点" in summarized[2]["content"]
    # Verify NO orphaned role="tool" message exists without an immediately preceding assistant(tool_calls)
    for i, msg in enumerate(summarized):
        if msg["role"] == "tool":
            prev = summarized[i - 1]
            assert prev["role"] == "assistant" and prev.get("tool_calls")

    # Fallback summary works cleanly when LLM summarizer raises
    fallback, rec3 = compact_messages(
        history,
        target_tokens=200,
        keep_recent_messages=2,
        llm_client=_SummaryLLM(fail_summary=True),
        force_summarize=True,
    )
    assert rec3 is not None
    assert rec3.strategy == "fallback_summary"
    assert "Detected single-track audio" in fallback[2]["content"]


class _OverflowThenSuccessLLM(BaseLLMClient):
    """Simulates a provider that raises context_length_exceeded once, then completes after compaction."""

    def __init__(self) -> None:
        self.tool_turn = 0
        self.overflow_raised = False

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        _ = (messages, temperature)
        if tools is None:
            return LLMResponse(content="已完成 inspect_audio（单轨），准备执行降噪。")

        self.tool_turn += 1
        if self.tool_turn == 1:
            return LLMResponse(
                tool_calls=[LLMToolCall(id="c1", name="inspect_audio", arguments={})],
                usage={"prompt_tokens": 500, "completion_tokens": 30, "total_tokens": 530},
            )
        if self.tool_turn == 2:
            return LLMResponse(
                tool_calls=[
                    LLMToolCall(id="c2", name="bash", arguments={"command": "python3 -c \"print('x' * 5000)\""})
                ],
                usage={"prompt_tokens": 1200, "completion_tokens": 30, "total_tokens": 1230},
            )
        if self.tool_turn == 3 and not self.overflow_raised:
            self.overflow_raised = True
            raise RuntimeError("BadRequestError: This model's maximum context length is 4096 tokens (context_length_exceeded).")
        if self.tool_turn == 4:
            return LLMResponse(
                tool_calls=[LLMToolCall(id="c3", name="denoise_audio", arguments={"level": "gentle"})],
                usage={"prompt_tokens": 800, "completion_tokens": 30, "total_tokens": 830},
            )
        return LLMResponse(content="上下文压缩后已顺利完成单轨降噪。")


def test_agent_proactive_and_reactive_compaction_end_to_end(tmp_path: Path) -> None:
    sr = 16000
    solo = write_wav(tmp_path / "solo.wav", make_speech_burst(1.5, sample_rate=sr, seed=5), sr)
    ws = EpisodeWorkspace.create(tmp_path / "ws", episode_id="ep_compact_e2e")
    ws.register_input_track(solo, speaker_hint="solo")

    llm = _OverflowThenSuccessLLM()
    agent = PodcastCopilotAgent(
        settings=Settings(_env_file=None, compact_keep_recent_messages=2),
        llm_client=llm,
    )
    res = agent.run(
        workspace=ws,
        instruction="检测音频并轻度降噪",
        max_context_tokens=2000,
    )

    assert res.completed_cleanly is True
    assert res.compaction_count >= 1
    assert any(c.trigger == "overflow_retry" for c in res.compactions)
    assert res.inputs_unmodified is True

    trace_events = [
        json.loads(line)["event"]
        for line in ws.trace_path.read_text(encoding="utf-8").splitlines()
    ]
    assert "context_compacted" in trace_events
