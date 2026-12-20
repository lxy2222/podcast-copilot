"""Generate short, playable demo audio samples for testing Podcast Copilot tools."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _clap(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(0.08 * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    burst = rng.standard_normal(n) * np.exp(-t / 0.014)
    return (0.8 * burst / (np.max(np.abs(burst)) + 1e-8)).astype(np.float32)


def _phrase(duration_sec: float, base_freq: float) -> np.ndarray:
    n = round(duration_sec * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    pitch = base_freq * (1.0 + 0.10 * np.sin(2 * np.pi * 1.4 * t) + 0.04 * np.sin(2 * np.pi * 3.5 * t))
    phase = 2 * np.pi * np.cumsum(pitch) / SAMPLE_RATE
    sig = (
        0.55 * np.sin(phase)
        + 0.28 * np.sin(2 * phase + 0.3)
        + 0.18 * np.sin(3 * phase + 0.9)
        + 0.10 * np.sin(4 * phase + 0.1)
    )
    syllables = 0.55 + 0.45 * np.sin(2 * np.pi * 4.5 * t)
    fade = np.minimum(1.0, np.minimum(t / 0.04, (duration_sec - t) / 0.04))
    out = sig * syllables * np.clip(fade, 0.0, 1.0)
    return (0.48 * out / (np.max(np.abs(out)) + 1e-8)).astype(np.float32)


def _mix(canvas: np.ndarray, seg: np.ndarray, start_sec: float) -> None:
    s = round(start_sec * SAMPLE_RATE)
    if s >= canvas.size or s + seg.size <= 0:
        return
    src0 = max(0, -s)
    dst0 = max(0, s)
    length = min(seg.size - src0, canvas.size - dst0)
    canvas[dst0 : dst0 + length] += seg[src0 : src0 + length]


def generate_all(root: Path) -> None:
    # 1. Single-track noisy demo (~6s): audible room hiss + 60Hz hum in silent gaps
    rng1 = np.random.default_rng(42)
    n1 = int(6.0 * SAMPLE_RATE)
    t1 = np.arange(n1) / SAMPLE_RATE
    solo = np.zeros(n1, dtype=np.float32)
    _mix(solo, _phrase(1.4, base_freq=165.0), 1.0)
    _mix(solo, _phrase(1.5, base_freq=190.0), 3.3)
    hiss_and_hum = (
        0.045 * rng1.standard_normal(n1) + 0.03 * np.sin(2 * np.pi * 60.0 * t1)
    ).astype(np.float32)
    _write_wav(root / "single_track" / "solo_noisy.wav", solo + hiss_and_hum)

    # 2. Multi-track offset demo (~7.5s): xiaoyu.wav (ref) + chuchu.wav (starts 1.75s LATE -> shift=+1.75s)
    rng2 = np.random.default_rng(99)
    n2 = int(7.5 * SAMPLE_RATE)
    xiaoyu = np.zeros(n2, dtype=np.float32)
    chuchu_synced = np.zeros(n2, dtype=np.float32)

    clap = _clap(seed=7)
    for ct in (2.0, 2.35, 2.7):
        _mix(xiaoyu, clap, ct)
        _mix(chuchu_synced, 0.85 * clap, ct)

    p_a1 = _phrase(1.2, base_freq=150.0)
    p_b1 = _phrase(1.3, base_freq=225.0)
    p_a2 = _phrase(1.0, base_freq=160.0)

    _mix(xiaoyu, p_a1, 3.2)
    _mix(chuchu_synced, 0.16 * p_a1, 3.2)

    _mix(chuchu_synced, p_b1, 4.6)
    _mix(xiaoyu, 0.16 * p_b1, 4.6)

    _mix(xiaoyu, p_a2, 6.1)
    _mix(chuchu_synced, 0.16 * p_a2, 6.1)

    # chuchu.wav starts 1.75s late -> align_tracks should recover shift_sec ~= +1.750s
    shift_samples = round(1.75 * SAMPLE_RATE)
    chuchu_late = chuchu_synced[shift_samples:].copy()

    xiaoyu_noisy = xiaoyu + (0.02 * rng2.standard_normal(xiaoyu.size)).astype(np.float32)
    chuchu_noisy = chuchu_late + (0.02 * rng2.standard_normal(chuchu_late.size)).astype(np.float32)

    _write_wav(root / "multi_track" / "xiaoyu.wav", xiaoyu_noisy)
    _write_wav(root / "multi_track" / "chuchu.wav", chuchu_noisy)

    print(f"Generated demo audio samples under: {root}")
    print("  - single_track/solo_noisy.wav (6.0s mono with 60Hz hum + room hiss)")
    print("  - multi_track/xiaoyu.wav (7.5s ref) + multi_track/chuchu.wav (5.75s, true shift=+1.750s)")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    generate_all(project_root / "demo_samples")
