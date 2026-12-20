"""CLI and Feishu audio input normalization."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg", ".opus", ".aiff", ".aif"}
)


class TrackInput(BaseModel):
    """Normalized reference to a single input audio file."""

    path: Path
    speaker_hint: str | None = None


class EpisodeInput(BaseModel):
    """Normalized episode audio input accepted by the Agent and tools."""

    tracks: list[TrackInput]
    source_mode: Literal["single_file", "multi_file", "directory"]


def _parse_single_spec(spec: str) -> tuple[str | None, Path]:
    """Parse either 'path' or 'speaker=path' safely."""
    direct = Path(spec).expanduser()
    if direct.exists():
        return None, direct.resolve()

    if "=" in spec:
        speaker, raw_path = spec.split("=", 1)
        speaker_clean = speaker.strip()
        if speaker_clean and "/" not in speaker_clean and "\\" not in speaker_clean:
            candidate = Path(raw_path).expanduser()
            if candidate.exists():
                return speaker_clean, candidate.resolve()
            raise FileNotFoundError(f"Audio path not found for speaker '{speaker_clean}': {raw_path}")

    raise FileNotFoundError(f"Audio input path not found: {spec}")


def _is_supported_audio(path: Path) -> bool:
    return (
        path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
    )


def normalize_audio_inputs(raw_inputs: Sequence[str]) -> EpisodeInput:
    """Normalize single file, multi-file (with optional speaker=path), or directory input."""
    if not raw_inputs:
        raise ValueError("At least one audio file or directory must be provided.")

    parsed: list[tuple[str | None, Path]] = [_parse_single_spec(item) for item in raw_inputs]

    # Single directory input: auto-scan supported audio files
    if len(parsed) == 1 and parsed[0][1].is_dir():
        directory = parsed[0][1]
        audio_files = sorted(p for p in directory.iterdir() if _is_supported_audio(p))
        if not audio_files:
            raise ValueError(
                f"No supported audio files found in directory: {directory} "
                f"(supported: {', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))})"
            )
        tracks = [
            TrackInput(path=p.resolve(), speaker_hint=p.stem)
            for p in audio_files
        ]
        return EpisodeInput(tracks=tracks, source_mode="directory")

    # Otherwise every entry must be a supported audio file (not a directory)
    tracks: list[TrackInput] = []
    for speaker_hint, path in parsed:
        if path.is_dir():
            raise ValueError(
                f"Cannot mix directories with other inputs: {path}. "
                "Pass either a single directory or one/more audio files."
            )
        if not _is_supported_audio(path):
            raise ValueError(
                f"Unsupported audio file extension for '{path.name}'. "
                f"Supported: {', '.join(sorted(SUPPORTED_AUDIO_EXTENSIONS))}"
            )
        tracks.append(
            TrackInput(
                path=path.resolve(),
                speaker_hint=speaker_hint or path.stem,
            )
        )

    mode: Literal["single_file", "multi_file"] = (
        "single_file" if len(tracks) == 1 else "multi_file"
    )
    return EpisodeInput(tracks=tracks, source_mode=mode)
