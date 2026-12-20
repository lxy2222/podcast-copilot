"""Transcription tool supporting single-track, per-track multi-host, and mixed diarized modes."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from podcast_copilot.providers.asr import (
    ASRProvider,
    TranscriptResult,
    TranscriptSegment,
    build_asr_provider,
)
from podcast_copilot.tools.base import BaseTool, ToolContext, ToolResult


class TranscribeAudioArgs(BaseModel):
    """Arguments for the transcribe_audio tool."""

    paths: list[str] | None = Field(
        default=None,
        description=(
            "Optional audio file path(s) to transcribe. If omitted, prefers denoised tracks, "
            "then aligned tracks, then original workspace input tracks."
        ),
    )
    mode: Literal["auto", "per_track", "mixed"] = Field(
        default="auto",
        description=(
            "'per_track' transcribes each host track independently with exact speaker labels; "
            "'mixed' mixes aligned tracks and transcribes once using ASR speaker diarization "
            "(50% lower API cost for dual-track); 'auto' uses mixed when aligned tracks exist "
            "with MiniMax diarization, or per_track when requested."
        ),
    )
    language: str | None = Field(
        default=None,
        description="Optional BCP-47 language hint (e.g. 'zh', 'en'). Omit for auto-detect/code-switch.",
    )


def format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS.cc for readable transcripts."""
    total_cs = max(0, round(seconds * 100))
    cs = total_cs % 100
    total_sec = total_cs // 100
    sec = total_sec % 60
    total_min = total_sec // 60
    minute = total_min % 60
    hour = total_min // 60
    if hour > 0:
        return f"{hour:02d}:{minute:02d}:{sec:02d}.{cs:02d}"
    return f"{minute:02d}:{sec:02d}.{cs:02d}"


def format_readable_transcript(result: TranscriptResult) -> str:
    """Render TranscriptResult into a clean human-readable timestamped script."""
    lines: list[str] = []
    for seg in result.segments:
        speaker_prefix = f"{seg.speaker}: " if seg.speaker else ""
        lines.append(
            f"[{format_timestamp(seg.start_sec)} - {format_timestamp(seg.end_sec)}] "
            f"{speaker_prefix}{seg.text}"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def _mix_tracks_for_asr(paths: list[Path], out_path: Path, *, ffmpeg_bin: str) -> Path:
    cmd = [ffmpeg_bin, "-nostdin", "-y", "-v", "error"]
    for p in paths:
        cmd.extend(["-i", str(p)])
    cmd.extend(
        [
            "-filter_complex",
            f"amix=inputs={len(paths)}:duration=longest:normalize=1",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-b:a",
            "64k",
            str(out_path),
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg mix for ASR failed: {proc.stderr.strip()}")
    return out_path


class TranscribeAudioTool(BaseTool):
    """Transcribe episode audio into a unified timestamped transcript JSON & readable script."""

    name = "transcribe_audio"
    description = (
        "Transcribe single-track or multi-track podcast audio into a timestamped transcript "
        "(artifacts/transcript.json and artifacts/transcript.txt). Supports automatic chunking "
        "for long episodes and optional 'mixed' mode to cut multi-track ASR cost in half."
    )
    args_schema = TranscribeAudioArgs

    def __init__(self, provider: ASRProvider | None = None) -> None:
        self._custom_provider = provider

    def execute(self, args: TranscribeAudioArgs, ctx: ToolContext) -> ToolResult:  # type: ignore[override]
        targets = self._resolve_targets(args.paths, ctx)
        if not targets:
            return ToolResult(
                ok=False,
                summary="No audio files available to transcribe.",
                error="No paths provided and no tracks registered in workspace.",
            )

        provider = self._custom_provider or build_asr_provider(ctx.settings)
        effective_mode = args.mode
        if effective_mode == "auto":
            effective_mode = "per_track" if len(targets) > 1 else "mixed"

        all_segments: list[TranscriptSegment] = []
        max_duration = 0.0

        def _progress(msg: str) -> None:
            ctx.report_progress(self.name, msg)

        if len(targets) == 1:
            audio_path, speaker_hint = targets[0]
            segs, dur = provider.transcribe_file(
                audio_path,
                language=args.language,
                ffmpeg_bin=ctx.settings.ffmpeg_bin,
                ffprobe_bin=ctx.settings.ffprobe_bin,
                on_progress=_progress,
            )
            max_duration = dur
            for seg in segs:
                if not seg.speaker and speaker_hint:
                    seg.speaker = speaker_hint
                seg.source_track = audio_path.name
                all_segments.append(seg)
        elif effective_mode == "mixed":
            mix_path = ctx.workspace.artifact_path("asr_mixed_input.mp3")
            _progress(f"Mixing {len(targets)} tracks into {mix_path.name} for ASR...")
            _mix_tracks_for_asr(
                [p for p, _ in targets],
                mix_path,
                ffmpeg_bin=ctx.settings.ffmpeg_bin,
            )
            segs, dur = provider.transcribe_file(
                mix_path,
                language=args.language,
                ffmpeg_bin=ctx.settings.ffmpeg_bin,
                ffprobe_bin=ctx.settings.ffprobe_bin,
                on_progress=_progress,
            )
            max_duration = dur
            for seg in segs:
                seg.source_track = mix_path.name
                all_segments.append(seg)
        else:
            for idx, (audio_path, speaker_hint) in enumerate(targets, start=1):
                _progress(f"Transcribing track {idx}/{len(targets)}: {audio_path.name}...")
                segs, dur = provider.transcribe_file(
                    audio_path,
                    language=args.language,
                    ffmpeg_bin=ctx.settings.ffmpeg_bin,
                    ffprobe_bin=ctx.settings.ffprobe_bin,
                    on_progress=_progress,
                )
                max_duration = max(max_duration, dur)
                for seg in segs:
                    seg.speaker = speaker_hint or seg.speaker or audio_path.stem
                    seg.source_track = audio_path.name
                    all_segments.append(seg)

        all_segments.sort(key=lambda s: (s.start_sec, s.end_sec))
        for idx, seg in enumerate(all_segments):
            seg.id = idx

        full_text = "\n".join(
            f"{seg.speaker}: {seg.text}" if seg.speaker else seg.text
            for seg in all_segments
        )
        result = TranscriptResult(
            provider=provider.provider_name,
            model=provider.model_name,
            duration_sec=round(max_duration, 3),
            language=args.language,
            full_text=full_text,
            segments=all_segments,
        )

        json_path = ctx.workspace.artifact_path("transcript.json")
        json_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        ctx.workspace.register_artifact("transcript_json", json_path)

        txt_path = ctx.workspace.artifact_path("transcript.txt")
        readable = format_readable_transcript(result)
        txt_path.write_text(readable, encoding="utf-8")
        ctx.workspace.register_artifact("transcript_txt", txt_path)

        preview_lines = readable.splitlines()[:12]
        preview = "\n".join(preview_lines)
        if len(readable.splitlines()) > 12:
            preview += f"\n... ({len(all_segments)} segments total)"

        return ToolResult(
            ok=True,
            summary=(
                f"Transcribed {len(targets)} track(s) via {provider.provider_name}/{provider.model_name} "
                f"(mode={effective_mode}, {len(all_segments)} segments, duration={max_duration:.1f}s)."
            ),
            data={
                "provider": provider.provider_name,
                "model": provider.model_name,
                "mode": effective_mode,
                "duration_sec": result.duration_sec,
                "segment_count": len(all_segments),
                "char_count": len(full_text),
                "transcript_json_path": str(json_path),
                "transcript_txt_path": str(txt_path),
                "preview": preview,
            },
            artifacts={
                "transcript_json": str(json_path),
                "transcript_txt": str(txt_path),
            },
        )

    @staticmethod
    def _resolve_targets(
        explicit_paths: list[str] | None,
        ctx: ToolContext,
    ) -> list[tuple[Path, str | None]]:
        if explicit_paths:
            return [(Path(p).expanduser().resolve(), Path(p).stem) for p in explicit_paths]

        stem_to_speaker = {
            Path(t.original_path).stem: (t.speaker_hint or Path(t.original_path).stem)
            for t in ctx.workspace.manifest.tracks
        }

        def _match_speaker(stem: str) -> str:
            for orig_stem, spk in stem_to_speaker.items():
                if stem == orig_stem or stem.startswith(f"{orig_stem}_"):
                    return spk
            return stem

        denoised: list[tuple[Path, str | None]] = []
        for key, rel in ctx.workspace.manifest.artifacts.items():
            if key.startswith("denoised_"):
                p = (ctx.workspace.root_dir / rel).resolve()
                if p.is_file():
                    denoised.append((p, _match_speaker(p.stem)))
        if denoised:
            return denoised

        aligned: list[tuple[Path, str | None]] = []
        for key, rel in ctx.workspace.manifest.artifacts.items():
            if key.startswith("aligned_") and key != "aligned_preview_mix":
                p = (ctx.workspace.root_dir / rel).resolve()
                if p.is_file():
                    aligned.append((p, _match_speaker(p.stem)))
        if aligned:
            return aligned

        return [
            (Path(t.original_path).resolve(), t.speaker_hint or Path(t.original_path).stem)
            for t in ctx.workspace.manifest.tracks
        ]
