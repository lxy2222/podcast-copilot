"""Audacity label generation, timestamp validation, and chunked LLM editorial analysis."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from podcast_copilot.agent.llm import BaseLLMClient, OpenAICompatibleLLMClient
from podcast_copilot.memory.profile import PodcastProfile
from podcast_copilot.providers.asr import TranscriptResult, TranscriptSegment
from podcast_copilot.tools.base import BaseTool, ToolContext, ToolResult
from podcast_copilot.tools.transcribe import format_timestamp


class LabelSegment(BaseModel):
    """One keep/delete editorial decision interval."""

    start_sec: float = Field(..., ge=0.0)
    end_sec: float = Field(..., gt=0.0)
    action: Literal["KEEP", "DEL"]
    reason: str = Field(..., min_length=1)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


class WriteAudacityLabelsArgs(BaseModel):
    """Arguments for the write_audacity_labels tool."""

    segments: list[LabelSegment] | None = Field(
        default=None,
        description=(
            "Explicit list of KEEP/DEL segments to write. If omitted and auto_analyze=True, "
            "the tool loads transcript.json and performs chunked LLM editorial analysis."
        ),
    )
    auto_analyze: bool = Field(
        default=True,
        description=(
            "When segments is omitted, automatically analyze transcript.json in chunks using "
            "the active PodcastProfile and episode instruction."
        ),
    )
    transcript_path: str | None = Field(
        default=None,
        description="Optional path to transcript.json (defaults to workspace transcript_json artifact).",
    )
    instruction: str | None = Field(
        default=None,
        description="Episode-specific editing instruction overriding general profile preferences.",
    )
    fill_unlabeled_as_keep: bool = Field(
        default=True,
        description="Fill gaps between DEL/KEEP annotations with explicit [KEEP] segments.",
    )
    output_filename: str = Field(
        default="audacity_labels.txt",
        description="Output filename inside workspace artifacts/ for the Audacity label track.",
    )


def _sanitize_label_text(text: str) -> str:
    return " ".join(text.replace("\t", " ").splitlines()).strip()


def normalize_label_segments(
    segments: list[LabelSegment],
    *,
    max_duration_sec: float | None = None,
    fill_unlabeled_as_keep: bool = True,
    min_gap_sec: float = 0.25,
) -> list[LabelSegment]:
    """Clamp, sort, deduplicate overlaps, and optionally fill uncovered timeline spans as KEEP."""
    cleaned: list[LabelSegment] = []
    for seg in segments:
        start = max(0.0, float(seg.start_sec))
        end = float(seg.end_sec)
        if max_duration_sec is not None and max_duration_sec > 0:
            start = min(start, max_duration_sec)
            end = min(end, max_duration_sec)
        if end - start < 0.05:
            continue
        cleaned.append(
            LabelSegment(
                start_sec=round(start, 3),
                end_sec=round(end, 3),
                action=seg.action,
                reason=_sanitize_label_text(seg.reason) or seg.action,
                confidence=seg.confidence,
            )
        )

    cleaned.sort(key=lambda s: (s.start_sec, s.end_sec))

    # Resolve overlaps cleanly
    resolved: list[LabelSegment] = []
    for seg in cleaned:
        if not resolved:
            resolved.append(seg)
            continue
        prev = resolved[-1]
        if seg.start_sec <= prev.end_sec + 0.05:
            if seg.action == prev.action:
                # Merge adjacent/overlapping segments of same action
                merged_reason = (
                    prev.reason
                    if seg.reason in prev.reason
                    else f"{prev.reason}; {seg.reason}"
                )
                resolved[-1] = LabelSegment(
                    start_sec=prev.start_sec,
                    end_sec=max(prev.end_sec, seg.end_sec),
                    action=prev.action,
                    reason=merged_reason[:160],
                    confidence=round((prev.confidence + seg.confidence) / 2.0, 3),
                )
                continue
            # Different actions overlapping: trim later segment start to prev.end_sec
            trimmed_start = prev.end_sec
            if seg.end_sec - trimmed_start >= 0.05:
                resolved.append(
                    LabelSegment(
                        start_sec=round(trimmed_start, 3),
                        end_sec=seg.end_sec,
                        action=seg.action,
                        reason=seg.reason,
                        confidence=seg.confidence,
                    )
                )
        else:
            resolved.append(seg)

    if not fill_unlabeled_as_keep or max_duration_sec is None or max_duration_sec <= 0:
        return resolved

    # Fill uncovered intervals with [KEEP] so Audacity clearly marks both KEEP and DEL
    filled: list[LabelSegment] = []
    cursor = 0.0
    for seg in resolved:
        if seg.start_sec - cursor >= min_gap_sec:
            filled.append(
                LabelSegment(
                    start_sec=round(cursor, 3),
                    end_sec=round(seg.start_sec, 3),
                    action="KEEP",
                    reason="正常节目内容保留",
                    confidence=0.9,
                )
            )
        filled.append(seg)
        cursor = max(cursor, seg.end_sec)

    if max_duration_sec - cursor >= min_gap_sec:
        filled.append(
            LabelSegment(
                start_sec=round(cursor, 3),
                end_sec=round(max_duration_sec, 3),
                action="KEEP",
                reason="正常节目内容保留",
                confidence=0.9,
            )
        )

    # Merge any adjacent KEEP spans created during filling
    final: list[LabelSegment] = []
    for seg in filled:
        if final and final[-1].action == seg.action and abs(seg.start_sec - final[-1].end_sec) <= 0.05:
            reason = (
                final[-1].reason
                if seg.reason == "正常节目内容保留"
                else (seg.reason if final[-1].reason == "正常节目内容保留" else f"{final[-1].reason}; {seg.reason}")
            )
            final[-1] = LabelSegment(
                start_sec=final[-1].start_sec,
                end_sec=seg.end_sec,
                action=seg.action,
                reason=reason[:160],
                confidence=min(final[-1].confidence, seg.confidence),
            )
        else:
            final.append(seg)
    return final


def format_audacity_labels(segments: list[LabelSegment]) -> str:
    """Format segments into Audacity tab-separated label file text (UTF-8)."""
    lines = [
        f"{seg.start_sec:.3f}\t{seg.end_sec:.3f}\t[{seg.action}] {_sanitize_label_text(seg.reason)}"
        for seg in segments
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def chunk_transcript_segments(
    segments: list[TranscriptSegment],
    *,
    max_chars_per_chunk: int = 9000,
    overlap_segments: int = 3,
) -> list[list[TranscriptSegment]]:
    """Split transcript segments into overlapping windows suitable for LLM editorial analysis."""
    if not segments:
        return []

    chunks: list[list[TranscriptSegment]] = []
    idx = 0
    total = len(segments)
    while idx < total:
        chunk: list[TranscriptSegment] = []
        char_count = 0
        start_idx = idx
        while idx < total:
            seg = segments[idx]
            line_len = len(seg.text) + 32
            if chunk and char_count + line_len > max_chars_per_chunk:
                break
            chunk.append(seg)
            char_count += line_len
            idx += 1
        chunks.append(chunk)
        if idx >= total:
            break
        # Step back for overlap context while guaranteeing forward progress
        next_idx = max(start_idx + 1, idx - overlap_segments)
        idx = next_idx
    return chunks


def analyze_transcript_for_labels(
    transcript: TranscriptResult,
    *,
    llm_client: BaseLLMClient,
    profile: PodcastProfile | None = None,
    instruction: str | None = None,
    max_workers: int = 3,
    on_progress: Callable[[str], None] | None = None,
) -> list[LabelSegment]:
    """Run chunked LLM editorial analysis over a transcript to produce KEEP/DEL suggestions."""
    chunks = chunk_transcript_segments(transcript.segments)
    if not chunks:
        return []

    profile_block = profile.to_prompt_summary() if profile else "无特定节目档案，按通用播客自然聊天标准处理。"
    brief_block = instruction or "请标注建议删除的无效片段（设备试音、明显卡壳重录、冗长重复或偏题内容）以及值得重点保留的精彩互动。"

    system_prompt = (
        "你是一位经验丰富的播客剪辑师。请根据逐字稿时间戳、节目风格档案和本期需求，"
        "识别出建议删除（DEL）的片段和值得特别标注保留（KEEP）的精彩片段。\n"
        "规则优先级：本期明确需求 > 节目长期偏好 > 通用剪辑规则。\n"
        "请只返回严格 JSON 对象，格式为：\n"
        '{"segments": [{"start_sec": 12.34, "end_sec": 28.90, "action": "DEL", "reason": "简短中文原因", "confidence": 0.85}]}\n'
        "要求：\n"
        "1. start_sec 和 end_sec 必须严格来源于给定逐字稿中的时间戳，不可凭空编造超出范围的时间。\n"
        "2. 宁可保守也不要误删自然笑声、有默契的互动或核心观点。\n"
        "3. 每条 reason 控制在 25 个汉字以内，清晰说明为什么保留或删除。\n"
        "4. 如果当前片段没有需要删除或特别标注的内容，返回 {\"segments\": []}。"
    )

    total_chunks = len(chunks)
    if on_progress:
        on_progress(
            f"Analyzing transcript in {total_chunks} chunk(s) "
            f"(concurrency={min(max_workers, total_chunks)})..."
        )

    def _analyze_one(chunk_idx: int, chunk: list[TranscriptSegment]) -> list[LabelSegment]:
        t0 = time.monotonic()
        span = f"{format_timestamp(chunk[0].start_sec)} ~ {format_timestamp(chunk[-1].end_sec)}"
        if on_progress:
            on_progress(f"Analyzing chunk {chunk_idx}/{total_chunks} ({span})...")
        lines = [
            f"[{seg.start_sec:.2f}s - {seg.end_sec:.2f}s] ({format_timestamp(seg.start_sec)}) "
            f"{(seg.speaker + ': ') if seg.speaker else ''}{seg.text}"
            for seg in chunk
        ]
        user_prompt = (
            f"### 节目档案\n{profile_block}\n\n"
            f"### 本期剪辑需求\n{brief_block}\n\n"
            f"### 逐字稿片段 ({chunk_idx}/{total_chunks}，"
            f"时间范围 {chunk[0].start_sec:.2f}s ~ {chunk[-1].end_sec:.2f}s)\n"
            + "\n".join(lines)
        )
        raw = llm_client.complete_json(system_prompt, user_prompt, temperature=0.1)
        items: list[dict[str, Any]] = []
        if isinstance(raw, dict) and isinstance(raw.get("segments"), list):
            items = raw["segments"]
        elif isinstance(raw, list):
            items = raw

        win_start = max(0.0, chunk[0].start_sec - 1.0)
        win_end = chunk[-1].end_sec + 1.0
        chunk_segments: list[LabelSegment] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                seg = LabelSegment.model_validate(item)
            except ValidationError as exc:
                logging.getLogger(__name__).debug("Skipping malformed LLM label segment: %s", exc)
                continue
            if seg.end_sec <= win_start or seg.start_sec >= win_end:
                continue
            chunk_segments.append(seg)

        if on_progress:
            on_progress(
                f"Chunk {chunk_idx}/{total_chunks} done: "
                f"{len(chunk_segments)} candidate label(s) ({time.monotonic() - t0:.1f}s)"
            )
        return chunk_segments

    results_by_idx: dict[int, list[LabelSegment]] = {}
    worker_count = max(1, min(max_workers, total_chunks))
    if worker_count == 1:
        results_by_idx[1] = _analyze_one(1, chunks[0])
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            futures = {
                pool.submit(_analyze_one, idx, chunk): idx
                for idx, chunk in enumerate(chunks, start=1)
            }
            for fut in as_completed(futures):
                idx = futures[fut]
                results_by_idx[idx] = fut.result()

    collected: list[LabelSegment] = []
    for idx in range(1, total_chunks + 1):
        collected.extend(results_by_idx.get(idx, []))
    return collected


class WriteAudacityLabelsTool(BaseTool):
    """Write validated Audacity label tracks (.txt) and structured EDL (.json) into workspace."""

    name = "write_audacity_labels"
    description = (
        "Generate an Audacity-compatible label file (.txt, tab-separated KEEP/DEL markers) "
        "and structured edl.json. Can either write explicit segments or automatically analyze "
        "artifacts/transcript.json in chunks using the configured LLM and Podcast Profile."
    )
    args_schema = WriteAudacityLabelsArgs

    def __init__(
        self,
        *,
        llm_client: BaseLLMClient | None = None,
        profile: PodcastProfile | None = None,
    ) -> None:
        self._llm_client = llm_client
        self._profile = profile

    def execute(self, args: WriteAudacityLabelsArgs, ctx: ToolContext) -> ToolResult:  # type: ignore[override]
        transcript: TranscriptResult | None = None
        transcript_file = self._resolve_transcript_path(args.transcript_path, ctx)
        if transcript_file is not None and transcript_file.is_file():
            transcript = TranscriptResult.model_validate_json(
                transcript_file.read_text(encoding="utf-8")
            )

        max_duration = transcript.duration_sec if transcript else None
        raw_segments: list[LabelSegment]

        if args.segments is not None:
            raw_segments = list(args.segments)
        elif args.auto_analyze:
            if transcript is None:
                return ToolResult(
                    ok=False,
                    summary="Cannot auto-analyze labels without transcript.json.",
                    error="Run transcribe_audio first or pass explicit segments.",
                )
            client = self._llm_client or OpenAICompatibleLLMClient.from_settings(ctx.settings)
            raw_segments = analyze_transcript_for_labels(
                transcript,
                llm_client=client,
                profile=self._profile,
                instruction=args.instruction or ctx.workspace.manifest.instruction,
                on_progress=lambda msg: ctx.report_progress(self.name, msg),
            )
        else:
            return ToolResult(
                ok=False,
                summary="No segments provided and auto_analyze is disabled.",
                error="Provide segments or enable auto_analyze=True.",
            )

        normalized = normalize_label_segments(
            raw_segments,
            max_duration_sec=max_duration,
            fill_unlabeled_as_keep=args.fill_unlabeled_as_keep,
        )

        label_text = format_audacity_labels(normalized)
        labels_path = ctx.workspace.artifact_path(args.output_filename)
        labels_path.write_text(label_text, encoding="utf-8")
        ctx.workspace.register_artifact("audacity_labels", labels_path)

        del_segments = [s for s in normalized if s.action == "DEL"]
        keep_segments = [s for s in normalized if s.action == "KEEP"]
        total_del_sec = round(sum(s.end_sec - s.start_sec for s in del_segments), 3)
        total_keep_sec = round(sum(s.end_sec - s.start_sec for s in keep_segments), 3)

        edl_payload = {
            "episode_id": ctx.workspace.episode_id,
            "profile_id": self._profile.id if self._profile else ctx.workspace.manifest.profile_id,
            "duration_sec": max_duration,
            "summary": {
                "total_segments": len(normalized),
                "keep_count": len(keep_segments),
                "del_count": len(del_segments),
                "keep_duration_sec": total_keep_sec,
                "del_duration_sec": total_del_sec,
            },
            "audacity_labels_path": str(labels_path),
            "segments": [s.model_dump() for s in normalized],
        }
        edl_path = ctx.workspace.artifact_path("edl.json")
        edl_path.write_text(
            json.dumps(edl_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        ctx.workspace.register_artifact("edl_json", edl_path)

        return ToolResult(
            ok=True,
            summary=(
                f"Wrote Audacity labels to {labels_path.name}: {len(keep_segments)} KEEP "
                f"({total_keep_sec:.1f}s) and {len(del_segments)} DEL ({total_del_sec:.1f}s)."
            ),
            data=edl_payload["summary"]
            | {
                "audacity_labels_path": str(labels_path),
                "edl_path": str(edl_path),
                "sample_lines": label_text.splitlines()[:10],
            },
            artifacts={
                "audacity_labels": str(labels_path),
                "edl_json": str(edl_path),
            },
        )

    @staticmethod
    def _resolve_transcript_path(explicit: str | None, ctx: ToolContext) -> Path | None:
        if explicit:
            return Path(explicit).expanduser().resolve()
        rel = ctx.workspace.manifest.artifacts.get("transcript_json")
        if rel:
            return (ctx.workspace.root_dir / rel).resolve()
        candidate = ctx.workspace.artifacts_dir / "transcript.json"
        return candidate if candidate.is_file() else None
