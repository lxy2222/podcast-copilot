"""Unit tests for ASR providers, URL normalization, chunking, and transcribe_audio tool."""

from __future__ import annotations

from pathlib import Path

from podcast_copilot.config import Settings
from podcast_copilot.providers.asr import (
    ASRProvider,
    TranscriptSegment,
    normalize_minimax_stt_url,
)
from podcast_copilot.tools.base import ToolContext
from podcast_copilot.tools.transcribe import TranscribeAudioTool
from podcast_copilot.workspace import EpisodeWorkspace
from tests.audio_helpers import make_speech_burst, write_wav


class _MockASRProvider(ASRProvider):
    provider_name = "mock_asr"
    model_name = "mock-1.0"

    def __init__(self, *, max_chunk_sec: float | None = None) -> None:
        self.max_chunk_sec = max_chunk_sec
        self.calls: list[str] = []

    def transcribe_chunk(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
    ) -> list[TranscriptSegment]:
        _ = language
        self.calls.append(audio_path.name)
        return [
            TranscriptSegment(
                id=0,
                start_sec=0.2,
                end_sec=0.8,
                text=f"utterance from {audio_path.stem}",
                speaker="Speaker_1",
            )
        ]


def test_normalize_minimax_stt_url() -> None:
    assert normalize_minimax_stt_url("https://api.minimax.cn") == "https://api.minimax.cn/v1/speech_to_text"
    assert normalize_minimax_stt_url("https://api.minimax.cn/v1") == "https://api.minimax.cn/v1/speech_to_text"
    assert (
        normalize_minimax_stt_url("https://api.minimax.cn/v1/speech_to_text")
        == "https://api.minimax.cn/v1/speech_to_text"
    )
    assert normalize_minimax_stt_url("https://api.minimax.io/") == "https://api.minimax.io/v1/speech_to_text"


def test_transcribe_tool_per_track_and_mixed_modes(tmp_path: Path) -> None:
    sr = 16000
    a = write_wav(tmp_path / "xiaoyu.wav", make_speech_burst(1.5, sample_rate=sr, seed=1), sr)
    b = write_wav(tmp_path / "chuchu.wav", make_speech_burst(1.5, sample_rate=sr, seed=2), sr)

    ws = EpisodeWorkspace.create(tmp_path / "ws", episode_id="ep_asr_per_track")
    ws.register_input_track(a, speaker_hint="小宇")
    ws.register_input_track(b, speaker_hint="储储")
    ctx = ToolContext(workspace=ws, settings=Settings(_env_file=None))

    provider = _MockASRProvider()
    res = TranscribeAudioTool(provider=provider).run({"mode": "per_track"}, ctx)
    assert res.ok is True
    assert res.data["segment_count"] == 2
    assert len(provider.calls) == 2
    assert Path(res.data["transcript_json_path"]).is_file()
    assert Path(res.data["transcript_txt_path"]).is_file()

    # Mixed mode calls provider only once
    ws2 = EpisodeWorkspace.create(tmp_path / "ws", episode_id="ep_asr_mixed")
    ws2.register_input_track(a, speaker_hint="小宇")
    ws2.register_input_track(b, speaker_hint="储储")
    provider_mixed = _MockASRProvider()
    res_mixed = TranscribeAudioTool(provider=provider_mixed).run(
        {"mode": "mixed"},
        ToolContext(workspace=ws2, settings=Settings(_env_file=None)),
    )
    assert res_mixed.ok is True
    assert len(provider_mixed.calls) == 1


def test_asr_provider_auto_chunks_long_audio_and_offsets_timestamps(tmp_path: Path) -> None:
    sr = 16000
    wav = write_wav(tmp_path / "long_clip.wav", make_speech_burst(3.5, sample_rate=sr, seed=3), sr)
    provider = _MockASRProvider(max_chunk_sec=1.5)
    segs, duration = provider.transcribe_file(wav)
    assert duration >= 3.4
    assert len(provider.calls) >= 2
    # Timestamps should be strictly increasing across chunks
    assert segs[-1].start_sec > segs[0].start_sec + 1.0
