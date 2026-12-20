"""Unit tests for Audacity label formatting, overlap resolution, and chunked LLM analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from podcast_copilot.agent.llm import BaseLLMClient, LLMResponse
from podcast_copilot.config import Settings
from podcast_copilot.providers.asr import TranscriptResult, TranscriptSegment
from podcast_copilot.tools.audacity import (
    LabelSegment,
    WriteAudacityLabelsTool,
    chunk_transcript_segments,
    format_audacity_labels,
    normalize_label_segments,
)
from podcast_copilot.tools.base import ToolContext
from podcast_copilot.workspace import EpisodeWorkspace


class _MockEditorialLLM(BaseLLMClient):
    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        _ = (messages, tools, temperature)
        payload = {
            "segments": [
                {
                    "start_sec": 0.0,
                    "end_sec": 12.0,
                    "action": "DEL",
                    "reason": "开场试音与设备调试",
                    "confidence": 0.92,
                },
                {
                    "start_sec": 40.0,
                    "end_sec": 55.0,
                    "action": "DEL",
                    "reason": "重复前一段相同观点",
                    "confidence": 0.85,
                },
            ]
        }
        return LLMResponse(content=json.dumps(payload, ensure_ascii=False))


def test_normalize_and_format_audacity_labels() -> None:
    raw = [
        LabelSegment(start_sec=0.0, end_sec=10.0, action="DEL", reason="试音\t杂音\n测试"),
        LabelSegment(start_sec=8.0, end_sec=15.0, action="DEL", reason="继续试音"),
        LabelSegment(start_sec=30.0, end_sec=45.0, action="DEL", reason="口误重录"),
    ]
    normalized = normalize_label_segments(raw, max_duration_sec=60.0, fill_unlabeled_as_keep=True)
    # Expect: [0-15 DEL], [15-30 KEEP], [30-45 DEL], [45-60 KEEP]
    assert [(s.start_sec, s.end_sec, s.action) for s in normalized] == [
        (0.0, 15.0, "DEL"),
        (15.0, 30.0, "KEEP"),
        (30.0, 45.0, "DEL"),
        (45.0, 60.0, "KEEP"),
    ]

    txt = format_audacity_labels(normalized)
    lines = txt.strip().splitlines()
    assert len(lines) == 4
    for line in lines:
        cols = line.split("\t")
        assert len(cols) == 3
        assert float(cols[1]) > float(cols[0])
        assert cols[2].startswith("[KEEP] ") or cols[2].startswith("[DEL] ")


def test_write_audacity_labels_tool_auto_analyze(tmp_path: Path) -> None:
    ws = EpisodeWorkspace.create(tmp_path / "ws", episode_id="ep_labels")
    transcript = TranscriptResult(
        provider="mock",
        model="mock-1",
        duration_sec=80.0,
        full_text="demo",
        segments=[
            TranscriptSegment(id=0, start_sec=0.0, end_sec=12.0, speaker="小宇", text="喂喂测试一下麦克风"),
            TranscriptSegment(id=1, start_sec=12.5, end_sec=39.0, speaker="储储", text="欢迎来到日常重启"),
            TranscriptSegment(id=2, start_sec=40.0, end_sec=55.0, speaker="小宇", text="刚才那个点我再重复一遍"),
            TranscriptSegment(id=3, start_sec=56.0, end_sec=80.0, speaker="储储", text="哈哈哈哈这个太真实了"),
        ],
    )
    t_path = ws.artifact_path("transcript.json")
    t_path.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
    ws.register_artifact("transcript_json", t_path)

    chunks = chunk_transcript_segments(transcript.segments, max_chars_per_chunk=80, overlap_segments=1)
    assert len(chunks) >= 2

    ctx = ToolContext(workspace=ws, settings=Settings(_env_file=None))
    res = WriteAudacityLabelsTool(llm_client=_MockEditorialLLM()).run(
        {"auto_analyze": True, "instruction": "删除试音和重复"},
        ctx,
    )
    assert res.ok is True
    assert res.data["del_count"] == 2
    assert res.data["keep_count"] == 2

    labels_file = Path(res.data["audacity_labels_path"])
    edl_file = Path(res.data["edl_path"])
    assert labels_file.is_file()
    assert edl_file.is_file()
    content = labels_file.read_text(encoding="utf-8")
    assert "[DEL] 开场试音与设备调试" in content
    assert "[KEEP]" in content
