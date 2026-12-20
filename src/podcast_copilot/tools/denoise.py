"""Audio denoising and loudness enhancement tool with pluggable backend interface."""

from __future__ import annotations

import json
import subprocess
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, Field

from podcast_copilot.tools.base import BaseTool, ToolContext, ToolResult
from podcast_copilot.tools.inspect import probe_audio_file

DenoiseLevel = Literal["gentle", "standard", "strong"]


class DenoiseBackend(ABC):
    """Abstract interface for pluggable audio denoise engines (FFmpeg, DeepFilterNet, etc.)."""

    backend_name: str

    @abstractmethod
    def process(
        self,
        input_path: Path,
        output_path: Path,
        *,
        level: DenoiseLevel,
        normalize_loudness: bool,
        target_lufs: float,
    ) -> None:
        """Denoise input_path and write processed audio to output_path."""


class FFmpegDenoiseBackend(DenoiseBackend):
    """Default FFmpeg-based denoising and broadcast loudness normalization backend."""

    backend_name = "ffmpeg_afftdn"

    _LEVEL_FILTERS: ClassVar[dict[DenoiseLevel, str]] = {
        "gentle": "highpass=f=70,afftdn=nr=10:nf=-30:nt=w",
        "standard": "highpass=f=80,afftdn=nr=15:nf=-25:nt=w",
        "strong": "highpass=f=90,afftdn=nr=22:nf=-20:nt=w,acompressor=threshold=-20dB:ratio=2.5:attack=15:release=150",
    }

    def __init__(self, ffmpeg_bin: str = "ffmpeg") -> None:
        self.ffmpeg_bin = ffmpeg_bin

    def process(
        self,
        input_path: Path,
        output_path: Path,
        *,
        level: DenoiseLevel,
        normalize_loudness: bool,
        target_lufs: float,
    ) -> None:
        chain = [self._LEVEL_FILTERS[level]]
        if normalize_loudness:
            chain.append(f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11")

        cmd = [
            self.ffmpeg_bin,
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-i",
            str(input_path),
            "-af",
            ",".join(chain),
            "-c:a",
            "pcm_s16le",
            str(output_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"FFmpeg denoise failed for '{input_path.name}': {proc.stderr.strip()}"
            )


class DenoiseAudioArgs(BaseModel):
    """Arguments for the denoise_audio tool."""

    paths: list[str] | None = Field(
        default=None,
        description=(
            "Audio file path(s) to denoise. If omitted, uses aligned tracks when present "
            "or falls back to the original workspace input tracks."
        ),
    )
    level: DenoiseLevel = Field(
        default="gentle",
        description="Denoise strength: 'gentle' (recommended default), 'standard', or 'strong'.",
    )
    normalize_loudness: bool = Field(
        default=True,
        description="Whether to apply EBU R128 loudness normalization (loudnorm).",
    )
    target_lufs: float = Field(
        default=-16.0,
        ge=-30.0,
        le=-10.0,
        description="Target integrated loudness in LUFS when normalize_loudness is enabled.",
    )


class DenoiseAudioTool(BaseTool):
    """Apply non-destructive background noise reduction and optional loudness normalization."""

    name = "denoise_audio"
    description = (
        "Denoise one or more podcast audio files with configurable strength ('gentle', "
        "'standard', 'strong') and optional loudness normalization. Always writes output WAV "
        "files into the episode workspace without modifying source files."
    )
    args_schema = DenoiseAudioArgs

    def __init__(self, backend: DenoiseBackend | None = None) -> None:
        self._custom_backend = backend

    def execute(self, args: DenoiseAudioArgs, ctx: ToolContext) -> ToolResult:  # type: ignore[override]
        targets = self._resolve_targets(args.paths, ctx)
        if not targets:
            return ToolResult(
                ok=False,
                summary="No audio files available to denoise.",
                error="No paths provided and no input/aligned tracks registered in workspace.",
            )

        backend = self._custom_backend or FFmpegDenoiseBackend(ffmpeg_bin=ctx.settings.ffmpeg_bin)
        results: list[dict[str, object]] = []
        artifacts: dict[str, str] = {}

        for idx, src_path in enumerate(targets, start=1):
            resolved = src_path.expanduser().resolve()
            if not resolved.is_file():
                return ToolResult(
                    ok=False,
                    summary=f"Input file not found: {resolved}",
                    error=f"FileNotFoundError: {resolved}",
                )

            t0 = time.monotonic()
            ctx.report_progress(
                self.name,
                f"Processing track {idx}/{len(targets)}: {resolved.name} (level={args.level})...",
            )
            before = probe_audio_file(
                resolved,
                ffprobe_bin=ctx.settings.ffprobe_bin,
                ffmpeg_bin=ctx.settings.ffmpeg_bin,
            )
            out_path = ctx.workspace.artifact_path(f"denoised/{resolved.stem}_denoised.wav")
            backend.process(
                resolved,
                out_path,
                level=args.level,
                normalize_loudness=args.normalize_loudness,
                target_lufs=args.target_lufs,
            )
            after = probe_audio_file(
                out_path,
                ffprobe_bin=ctx.settings.ffprobe_bin,
                ffmpeg_bin=ctx.settings.ffmpeg_bin,
            )
            ctx.report_progress(
                self.name,
                f"Finished track {idx}/{len(targets)}: {out_path.name} ({time.monotonic() - t0:.1f}s)",
            )

            art_key = f"denoised_{resolved.stem}"
            ctx.workspace.register_artifact(art_key, out_path)
            artifacts[art_key] = str(out_path)
            results.append(
                {
                    "source_path": str(resolved),
                    "denoised_path": str(out_path),
                    "backend": backend.backend_name,
                    "level": args.level,
                    "normalize_loudness": args.normalize_loudness,
                    "before_mean_volume_db": before.mean_volume_db,
                    "after_mean_volume_db": after.mean_volume_db,
                    "before_max_volume_db": before.max_volume_db,
                    "after_max_volume_db": after.max_volume_db,
                    "duration_sec": after.duration_sec,
                }
            )

        report = {
            "backend": backend.backend_name,
            "level": args.level,
            "normalize_loudness": args.normalize_loudness,
            "target_lufs": args.target_lufs,
            "tracks": results,
        }
        report_path = ctx.workspace.artifact_path("denoise_report.json")
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        ctx.workspace.register_artifact("denoise_report", report_path)
        artifacts["denoise_report"] = str(report_path)

        return ToolResult(
            ok=True,
            summary=(
                f"Denoised {len(results)} track(s) with level='{args.level}' "
                f"(normalize={args.normalize_loudness}, backend={backend.backend_name})."
            ),
            data=report,
            artifacts=artifacts,
        )

    @staticmethod
    def _resolve_targets(explicit_paths: list[str] | None, ctx: ToolContext) -> list[Path]:
        if explicit_paths:
            return [Path(p) for p in explicit_paths]

        # Prefer aligned tracks if already generated in this workspace
        aligned: list[Path] = []
        for key, rel_path in ctx.workspace.manifest.artifacts.items():
            if key.startswith("aligned_") and key != "aligned_preview_mix":
                candidate = (ctx.workspace.root_dir / rel_path).resolve()
                if candidate.is_file():
                    aligned.append(candidate)
        if aligned:
            return aligned

        return [Path(t.original_path) for t in ctx.workspace.manifest.tracks]
