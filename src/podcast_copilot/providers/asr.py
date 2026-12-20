"""Pluggable ASR providers (MiniMax, OpenAI Whisper, Local Whisper) with long-audio chunking."""

from __future__ import annotations

import mimetypes
import subprocess
import tempfile
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from openai import OpenAI
from pydantic import BaseModel, Field

from podcast_copilot.config import Settings
from podcast_copilot.tools.inspect import probe_audio_file


class TranscriptSegment(BaseModel):
    """One timestamped utterance in an episode transcript."""

    id: int = 0
    start_sec: float
    end_sec: float
    text: str
    speaker: str | None = None
    source_track: str | None = None


class TranscriptResult(BaseModel):
    """Unified episode transcript saved to workspace artifacts/transcript.json."""

    provider: str
    model: str
    duration_sec: float
    language: str | None = None
    full_text: str
    segments: list[TranscriptSegment] = Field(default_factory=list)


def normalize_minimax_stt_url(base_url: str) -> str:
    """Resolve MiniMax speech_to_text endpoint cleanly from any base URL form."""
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith("/v1/speech_to_text"):
        return cleaned
    if cleaned.endswith("/v1"):
        return f"{cleaned}/speech_to_text"
    return f"{cleaned}/v1/speech_to_text"


class ASRProvider(ABC):
    """Abstract base class for speech-to-text providers."""

    provider_name: str
    model_name: str
    max_chunk_sec: float | None = None
    max_file_mb: float = 45.0

    @abstractmethod
    def transcribe_chunk(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
    ) -> list[TranscriptSegment]:
        """Transcribe a single chunk within provider duration/size limits."""

    def transcribe_file(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        ffmpeg_bin: str = "ffmpeg",
        ffprobe_bin: str = "ffprobe",
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[list[TranscriptSegment], float]:
        """Transcribe arbitrarily long audio, auto-splitting into provider-safe chunks."""
        resolved = audio_path.expanduser().resolve()
        probe = probe_audio_file(resolved, ffprobe_bin=ffprobe_bin, ffmpeg_bin=ffmpeg_bin)
        duration_sec = probe.duration_sec
        size_mb = resolved.stat().st_size / (1024 * 1024)

        needs_split = (
            self.max_chunk_sec is not None
            and (duration_sec > self.max_chunk_sec or size_mb > self.max_file_mb)
        )
        if not needs_split:
            if on_progress:
                on_progress(f"Transcribing {resolved.name} ({duration_sec:.1f}s)...")
            t0 = time.monotonic()
            segs = self.transcribe_chunk(resolved, language=language)
            if on_progress:
                on_progress(f"Transcribed {resolved.name}: {len(segs)} segments ({time.monotonic() - t0:.1f}s)")
            return segs, duration_sec

        assert self.max_chunk_sec is not None
        chunk_sec = self.max_chunk_sec
        all_segments: list[TranscriptSegment] = []
        with tempfile.TemporaryDirectory(prefix="pc_asr_chunks_") as tmp_dir:
            if on_progress:
                on_progress(
                    f"Splitting {resolved.name} ({duration_sec:.0f}s) into <= {int(chunk_sec)}s chunks..."
                )
            chunks = _split_audio_chunks(
                resolved,
                Path(tmp_dir),
                chunk_sec=chunk_sec,
                ffmpeg_bin=ffmpeg_bin,
                ffprobe_bin=ffprobe_bin,
            )
            total_chunks = len(chunks)
            for idx, (offset_sec, chunk_path) in enumerate(chunks, start=1):
                if on_progress:
                    on_progress(
                        f"Transcribing chunk {idx}/{total_chunks} (offset {offset_sec:.0f}s)..."
                    )
                t0 = time.monotonic()
                chunk_segs = self.transcribe_chunk(chunk_path, language=language)
                if on_progress:
                    on_progress(
                        f"Chunk {idx}/{total_chunks} done: {len(chunk_segs)} segments ({time.monotonic() - t0:.1f}s)"
                    )
                for seg in chunk_segs:
                    all_segments.append(
                        TranscriptSegment(
                            id=len(all_segments),
                            start_sec=round(seg.start_sec + offset_sec, 3),
                            end_sec=round(seg.end_sec + offset_sec, 3),
                            text=seg.text,
                            speaker=seg.speaker,
                            source_track=resolved.name,
                        )
                    )
        return all_segments, duration_sec


def _split_audio_chunks(
    source_path: Path,
    out_dir: Path,
    *,
    chunk_sec: float,
    ffmpeg_bin: str,
    ffprobe_bin: str,
) -> list[tuple[float, Path]]:
    """Split audio into compact mono 64kbps MP3 chunks for reliable cloud ASR upload."""
    pattern = out_dir / "chunk_%04d.mp3"
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-i",
        str(source_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "64k",
        "-f",
        "segment",
        "-segment_time",
        f"{chunk_sec:.3f}",
        "-reset_timestamps",
        "1",
        str(pattern),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg chunk split failed for '{source_path.name}': {proc.stderr.strip()}")

    chunk_files = sorted(out_dir.glob("chunk_*.mp3"))
    if not chunk_files:
        raise RuntimeError(f"No ASR chunks produced for '{source_path.name}'.")

    result: list[tuple[float, Path]] = []
    offset = 0.0
    for cf in chunk_files:
        result.append((offset, cf))
        info = probe_audio_file(cf, ffprobe_bin=ffprobe_bin, ffmpeg_bin=ffmpeg_bin)
        offset += info.duration_sec
    return result


class MiniMaxASRProvider(ASRProvider):
    """MiniMax Speech-to-Text (`asr-1.0`) provider supporting diarization & timestamps."""

    provider_name = "minimax"
    max_chunk_sec = 450.0
    max_file_mb = 45.0

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.minimax.cn",
        model: str = "asr-1.0",
        timeout_sec: float = 300.0,
    ) -> None:
        self.api_key = api_key
        self.endpoint = normalize_minimax_stt_url(base_url)
        self.model_name = model
        self.timeout_sec = timeout_sec

    def transcribe_chunk(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
    ) -> list[TranscriptSegment]:
        mime_type = mimetypes.guess_type(audio_path.name)[0] or "application/octet-stream"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        if language:
            headers["language"] = language

        data = {
            "model": self.model_name,
            "response_format": "verbose_json",
        }
        with audio_path.open("rb") as fh:
            files = {"file": (audio_path.name, fh, mime_type)}
            with httpx.Client(timeout=self.timeout_sec) as client:
                resp = client.post(self.endpoint, headers=headers, data=data, files=files)

        if resp.status_code >= 400:
            raise RuntimeError(
                f"MiniMax ASR request failed ({resp.status_code}) at {self.endpoint}: {resp.text[:500]}"
            )

        payload: dict[str, Any] = resp.json()
        return _parse_verbose_segments(payload, source_name=audio_path.name)


class OpenAIASRProvider(ASRProvider):
    """OpenAI Whisper-compatible `/audio/transcriptions` provider."""

    provider_name = "openai"
    max_chunk_sec = 600.0
    max_file_mb = 23.0

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "whisper-1",
        timeout_sec: float = 300.0,
    ) -> None:
        self.model_name = model
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_sec,
        )

    def transcribe_chunk(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
    ) -> list[TranscriptSegment]:
        with audio_path.open("rb") as fh:
            kwargs: dict[str, Any] = {
                "model": self.model_name,
                "file": fh,
                "response_format": "verbose_json",
                "timestamp_granularities": ["segment"],
            }
            if language:
                kwargs["language"] = language
            resp = self._client.audio.transcriptions.create(**kwargs)

        payload = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
        return _parse_verbose_segments(payload, source_name=audio_path.name)


class LocalWhisperASRProvider(ASRProvider):
    """Offline local transcription using optional faster-whisper package."""

    provider_name = "local_whisper"
    max_chunk_sec = None

    def __init__(self, *, model: str = "small", device: str = "auto") -> None:
        self.model_name = model
        self.device = device
        self._model: Any = None

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise RuntimeError(
                    "local_whisper requires the optional 'local-asr' dependency: "
                    "pip install -e '.[local-asr]'"
                ) from exc
            self._model = WhisperModel(self.model_name, device=self.device)
        return self._model

    def transcribe_chunk(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
    ) -> list[TranscriptSegment]:
        model = self._load_model()
        seg_iter, _info = model.transcribe(str(audio_path), language=language, vad_filter=True)
        out: list[TranscriptSegment] = []
        for idx, seg in enumerate(seg_iter):
            text = (seg.text or "").strip()
            if not text:
                continue
            out.append(
                TranscriptSegment(
                    id=idx,
                    start_sec=round(float(seg.start), 3),
                    end_sec=round(float(seg.end), 3),
                    text=text,
                    source_track=audio_path.name,
                )
            )
        return out


def _parse_verbose_segments(payload: dict[str, Any], *, source_name: str) -> list[TranscriptSegment]:
    raw_segments = payload.get("segments") or []
    parsed: list[TranscriptSegment] = []
    for idx, item in enumerate(raw_segments):
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        start = float(item.get("start", 0.0))
        end = float(item.get("end", start))
        speaker_raw = item.get("speaker")
        speaker = str(speaker_raw) if speaker_raw is not None else None
        parsed.append(
            TranscriptSegment(
                id=idx,
                start_sec=round(start, 3),
                end_sec=round(max(end, start), 3),
                text=text,
                speaker=speaker,
                source_track=source_name,
            )
        )

    if not parsed:
        fallback_text = str(payload.get("text") or "").strip()
        if fallback_text:
            duration = float(payload.get("duration") or 0.0)
            parsed.append(
                TranscriptSegment(
                    id=0,
                    start_sec=0.0,
                    end_sec=round(duration, 3),
                    text=fallback_text,
                    source_track=source_name,
                )
            )
    return parsed


def build_asr_provider(settings: Settings) -> ASRProvider:
    """Instantiate the configured ASR provider from Settings."""
    if settings.asr_provider == "local_whisper":
        return LocalWhisperASRProvider(model=settings.asr_model)

    api_key = settings.resolved_asr_api_key
    if not api_key:
        raise RuntimeError(
            f"ASR API key is not configured for provider '{settings.asr_provider}'. "
            "Set ASR_API_KEY in your .env file."
        )

    if settings.asr_provider == "minimax":
        return MiniMaxASRProvider(
            api_key=api_key,
            base_url=settings.resolved_asr_base_url,
            model=settings.asr_model,
        )

    if settings.asr_provider == "openai":
        return OpenAIASRProvider(
            api_key=api_key,
            base_url=settings.resolved_asr_base_url,
            model=settings.asr_model,
        )

    raise ValueError(f"Unsupported ASR provider: {settings.asr_provider!r}")
