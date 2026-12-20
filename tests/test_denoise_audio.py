"""Unit tests for non-destructive audio denoising (denoise_audio)."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from podcast_copilot.config import Settings
from podcast_copilot.tools.align import AlignTracksTool
from podcast_copilot.tools.base import ToolContext
from podcast_copilot.tools.denoise import DenoiseAudioTool
from podcast_copilot.workspace import EpisodeWorkspace
from tests.audio_helpers import (
    make_offset_multitrack_pair,
    make_speech_burst,
    place_segment,
    write_wav,
)


def _read_mono_wav_float(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return data, sr


def test_denoise_audio_reduces_background_noise_non_destructively(tmp_path: Path) -> None:
    sr = 16000
    rng = np.random.default_rng(123)
    duration = 4.0
    t = np.arange(int(sr * duration)) / sr

    # Clean speech burst in middle [1.2s, 2.8s], silent gaps at [0.0s, 1.0s] and [3.0s, 4.0s]
    clean = np.zeros_like(t, dtype=np.float32)
    place_segment(clean, make_speech_burst(1.6, sample_rate=sr, base_freq=180.0, seed=5), 1.2, sr)
    # Add prominent room hiss + 50Hz hum
    noise = (0.04 * rng.standard_normal(clean.size) + 0.03 * np.sin(2 * np.pi * 50.0 * t)).astype(np.float32)
    noisy = clean + noise
    noisy_path = write_wav(tmp_path / "noisy_solo.wav", noisy, sr)

    ws = EpisodeWorkspace.create(tmp_path / "ws", episode_id="ep_denoise")
    ws.register_input_track(noisy_path, speaker_hint="solo")
    ctx = ToolContext(workspace=ws, settings=Settings(_env_file=None))

    res = DenoiseAudioTool().run({"level": "standard", "normalize_loudness": False}, ctx)
    assert res.ok is True
    out_path = Path(res.data["tracks"][0]["denoised_path"])
    assert out_path.is_file()
    assert ws.verify_inputs_unmodified() is True

    # Measure RMS in trailing noise-only region [3.2s, 3.9s]
    before_sig, _ = _read_mono_wav_float(noisy_path)
    after_sig, _ = _read_mono_wav_float(out_path)
    before_rms = float(np.sqrt(np.mean(before_sig[int(3.2 * sr) : int(3.9 * sr)] ** 2)))
    after_rms = float(np.sqrt(np.mean(after_sig[int(3.2 * sr) : int(3.9 * sr)] ** 2)))
    assert after_rms < before_rms * 0.75, f"Expected noise reduction: before={before_rms:.4f}, after={after_rms:.4f}"


def test_denoise_audio_automatically_prefers_aligned_tracks(tmp_path: Path) -> None:
    sr = 16000
    ref_sig, tgt_sig = make_offset_multitrack_pair(shift_sec=0.8, duration_sec=5.0, sample_rate=sr)
    a_path = write_wav(tmp_path / "host_a.wav", ref_sig, sr)
    b_path = write_wav(tmp_path / "host_b.wav", tgt_sig, sr)

    ws = EpisodeWorkspace.create(tmp_path / "ws", episode_id="ep_pipe")
    ws.register_input_track(a_path, speaker_hint="A")
    ws.register_input_track(b_path, speaker_hint="B")
    ctx = ToolContext(workspace=ws, settings=Settings(_env_file=None))

    align_res = AlignTracksTool().run({"max_offset_sec": 5.0}, ctx)
    assert align_res.ok is True

    denoise_res = DenoiseAudioTool().run({"level": "gentle"}, ctx)
    assert denoise_res.ok is True
    sources = [Path(item["source_path"]).name for item in denoise_res.data["tracks"]]
    assert sorted(sources) == ["host_a_aligned.wav", "host_b_aligned.wav"]
    assert ws.verify_inputs_unmodified() is True
