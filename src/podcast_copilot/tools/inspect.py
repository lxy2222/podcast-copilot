"""Audio inspection tool for detecting single-track vs multi-track podcast recordings."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from podcast_copilot.tools.base import BaseTool, ToolContext, ToolResult

_MEAN_VOL_RE = re.compile(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB")
_MAX_VOL_RE = re.compile(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB")


class TrackProbeInfo(BaseModel):
    """Technical metadata for one inspected audio file."""

    path: str
    filename: str
    speaker_hint: str | None = None
    duration_sec: float
    sample_rate: int
    channels: int
    codec: str
    audio_stream_count: int
    bit_rate: int | None = None
    mean_volume_db: float | None = None
    max_volume_db: float | None = None
    stereo_channel_correlation: float | None = None


class InspectAudioArgs(BaseModel):
    """Arguments for the inspect_audio tool."""

    paths: list[str] | None = Field(
        default=None,
        description=(
            "Optional list of audio file paths to inspect. "
            "If omitted, inspects all input tracks registered in the current workspace."
        ),
    )


def probe_audio_file(
    path: Path,
    *,
    ffprobe_bin: str = "ffprobe",
    ffmpeg_bin: str = "ffmpeg",
    speaker_hint: str | None = None,
) -> TrackProbeInfo:
    """Inspect one audio file with ffprobe and volumedetect."""
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Audio file not found: {resolved}")

    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(resolved),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {resolved.name}: {proc.stderr.strip()}")

    meta: dict[str, Any] = json.loads(proc.stdout)
    audio_streams = [s for s in meta.get("streams", []) if s.get("codec_type") == "audio"]
    if not audio_streams:
        raise ValueError(f"No audio streams found in file: {resolved.name}")

    primary = audio_streams[0]
    fmt = meta.get("format", {})
    duration_raw = primary.get("duration") or fmt.get("duration") or "0"
    duration_sec = round(float(duration_raw), 3)
    sample_rate = int(primary.get("sample_rate") or 0)
    channels = int(primary.get("channels") or 0)
    codec = str(primary.get("codec_name") or "unknown")
    bit_rate_raw = primary.get("bit_rate") or fmt.get("bit_rate")
    bit_rate = int(bit_rate_raw) if bit_rate_raw and str(bit_rate_raw).isdigit() else None

    mean_vol, max_vol = _measure_volume_stats(resolved, ffmpeg_bin=ffmpeg_bin)
    stereo_corr: float | None = None
    if channels == 2 and duration_sec > 0.1:
        stereo_corr = _estimate_stereo_correlation(resolved, ffmpeg_bin=ffmpeg_bin)

    return TrackProbeInfo(
        path=str(resolved),
        filename=resolved.name,
        speaker_hint=speaker_hint,
        duration_sec=duration_sec,
        sample_rate=sample_rate,
        channels=channels,
        codec=codec,
        audio_stream_count=len(audio_streams),
        bit_rate=bit_rate,
        mean_volume_db=mean_vol,
        max_volume_db=max_vol,
        stereo_channel_correlation=stereo_corr,
    )


def _measure_volume_stats(path: Path, *, ffmpeg_bin: str) -> tuple[float | None, float | None]:
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-af",
            "volumedetect",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    stderr = proc.stderr
    mean_match = _MEAN_VOL_RE.search(stderr)
    max_match = _MAX_VOL_RE.search(stderr)
    mean_vol = float(mean_match.group(1)) if mean_match else None
    max_vol = float(max_match.group(1)) if max_match else None
    return mean_vol, max_vol


def _estimate_stereo_correlation(
    path: Path,
    *,
    ffmpeg_bin: str,
    sample_seconds: int = 30,
) -> float | None:
    """Estimate Pearson correlation between L/R channels on a short downsampled window."""
    proc = subprocess.run(
        [
            ffmpeg_bin,
            "-nostdin",
            "-v",
            "error",
            "-t",
            str(sample_seconds),
            "-i",
            str(path),
            "-ac",
            "2",
            "-ar",
            "8000",
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout:
        return None
    samples = np.frombuffer(proc.stdout, dtype=np.float32)
    if samples.size < 400:
        return None
    frames = samples[: (samples.size // 2) * 2].reshape(-1, 2)
    left = frames[:, 0] - np.mean(frames[:, 0])
    right = frames[:, 1] - np.mean(frames[:, 1])
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom < 1e-8:
        return 0.0
    return round(float(np.dot(left, right) / denom), 4)


def classify_track_layout(
    tracks: list[TrackProbeInfo],
) -> tuple[
    Literal[
        "single_track",
        "multi_file_tracks",
        "single_file_multistream",
        "single_file_split_stereo",
    ],
    bool,
    str,
]:
    """Decide track topology and whether time alignment is recommended."""
    if len(tracks) >= 2:
        return (
            "multi_file_tracks",
            True,
            f"Detected {len(tracks)} separate audio files; multi-track alignment is recommended.",
        )

    only = tracks[0]
    if only.audio_stream_count > 1:
        return (
            "single_file_multistream",
            False,
            (
                f"Detected 1 file containing {only.audio_stream_count} audio streams "
                "(hardware/container synced; time alignment can usually be skipped)."
            ),
        )

    if (
        only.channels == 2
        and only.stereo_channel_correlation is not None
        and abs(only.stereo_channel_correlation) < 0.15
    ):
        return (
            "single_file_split_stereo",
            False,
            (
                "Detected 1 stereo file whose L/R channels appear independent "
                f"(correlation={only.stereo_channel_correlation}); likely split-channel dual recording "
                "that is already time-synced."
            ),
        )

    return (
        "single_track",
        False,
        "Detected single-track podcast audio; skip track alignment.",
    )


class InspectAudioTool(BaseTool):
    """Inspect episode audio files to determine single-track vs multi-track topology."""

    name = "inspect_audio"
    description = (
        "Inspect input audio files using ffprobe/ffmpeg to detect whether the episode is "
        "single-track or multi-track, extract duration/sample rate/channels/volume, and decide "
        "whether track alignment is required."
    )
    args_schema = InspectAudioArgs

    def execute(self, args: InspectAudioArgs, ctx: ToolContext) -> ToolResult:  # type: ignore[override]
        targets: list[tuple[Path, str | None]] = []
        if args.paths:
            targets = [(Path(p), Path(p).stem) for p in args.paths]
        else:
            targets = [
                (Path(t.original_path), t.speaker_hint)
                for t in ctx.workspace.manifest.tracks
            ]

        if not targets:
            return ToolResult(
                ok=False,
                summary="No audio tracks available to inspect.",
                error="No paths provided and no input tracks registered in workspace.",
            )

        probed = [
            probe_audio_file(
                path,
                ffprobe_bin=ctx.settings.ffprobe_bin,
                ffmpeg_bin=ctx.settings.ffmpeg_bin,
                speaker_hint=speaker,
            )
            for path, speaker in targets
        ]
        track_mode, needs_alignment, recommendation = classify_track_layout(probed)

        report = {
            "track_mode": track_mode,
            "track_count": len(probed),
            "needs_alignment": needs_alignment,
            "recommendation": recommendation,
            "tracks": [item.model_dump() for item in probed],
        }
        report_path = ctx.workspace.artifact_path("inspect_report.json")
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        ctx.workspace.register_artifact("inspect_report", report_path)

        return ToolResult(
            ok=True,
            summary=recommendation,
            data=report,
            artifacts={"inspect_report": str(report_path)},
        )
