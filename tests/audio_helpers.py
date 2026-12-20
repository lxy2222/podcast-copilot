"""Synthetic WAV audio helpers for deterministic unit tests and demo generation."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = 16000) -> Path:
    """Write mono (N,) or stereo (N, 2) float32/float64 audio in [-1, 1] to 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        channels = 1
    elif arr.ndim == 2 and arr.shape[1] in (1, 2):
        channels = arr.shape[1]
    else:
        raise ValueError(f"Expected 1D or (N, 2) audio array, got shape {arr.shape}")

    clipped = np.clip(arr, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype("<i2")

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def make_clap(sample_rate: int = 16000, duration_sec: float = 0.08, seed: int = 1) -> np.ndarray:
    """Synthesize a sharp broadband clap burst useful as a realistic sync marker."""
    rng = np.random.default_rng(seed)
    n = round(duration_sec * sample_rate)
    t = np.arange(n) / sample_rate
    env = np.exp(-t / 0.015)
    burst = rng.standard_normal(n) * env
    return (0.75 * burst / (np.max(np.abs(burst)) + 1e-8)).astype(np.float32)


def make_speech_burst(
    duration_sec: float,
    *,
    sample_rate: int = 16000,
    base_freq: float = 175.0,
    seed: int = 42,
) -> np.ndarray:
    """Synthesize a voice-like harmonic + formant-modulated burst."""
    rng = np.random.default_rng(seed)
    n = round(duration_sec * sample_rate)
    t = np.arange(n) / sample_rate

    # Syllabic amplitude modulation (3-5 Hz) + pitch contour
    pitch = base_freq * (1.0 + 0.12 * np.sin(2.0 * np.pi * 1.3 * t) + 0.05 * np.sin(2.0 * np.pi * 3.1 * t))
    phase = 2.0 * np.pi * np.cumsum(pitch) / sample_rate
    sig = (
        0.55 * np.sin(phase)
        + 0.30 * np.sin(2.0 * phase + 0.4)
        + 0.20 * np.sin(3.0 * phase + 1.1)
        + 0.12 * np.sin(5.0 * phase + 0.2)
        + 0.08 * rng.standard_normal(n)
    )
    syllable_env = 0.55 + 0.45 * np.sin(2.0 * np.pi * 4.2 * t + rng.uniform(0, 2 * np.pi))
    fade = np.minimum(1.0, np.minimum(t / 0.03, (duration_sec - t) / 0.03))
    out = sig * syllable_env * np.clip(fade, 0.0, 1.0)
    return (0.45 * out / (np.max(np.abs(out)) + 1e-8)).astype(np.float32)


def place_segment(canvas: np.ndarray, segment: np.ndarray, start_sec: float, sample_rate: int) -> None:
    """Mix a short segment onto canvas starting at start_sec."""
    start = round(start_sec * sample_rate)
    if start >= canvas.size or start + segment.size <= 0:
        return
    src_start = max(0, -start)
    dst_start = max(0, start)
    copy_len = min(segment.size - src_start, canvas.size - dst_start)
    canvas[dst_start : dst_start + copy_len] += segment[src_start : src_start + copy_len]


def make_offset_multitrack_pair(
    *,
    shift_sec: float,
    duration_sec: float = 7.0,
    sample_rate: int = 16000,
    noise_level: float = 0.012,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate two podcast host tracks where target requires shift_sec to align with ref.

    Convention:
        - shift_sec > 0: target started LATE by shift_sec (events appear shift_sec earlier in target),
          so aligning target onto ref requires prepending +shift_sec of silence.
        - shift_sec < 0: target started EARLY by abs(shift_sec) (events appear abs(shift_sec) later
          in target), so aligning target onto ref requires trimming abs(shift_sec) from target start.
    """
    rng = np.random.default_rng(seed)
    n = round(duration_sec * sample_rate)
    ref_clean = np.zeros(n, dtype=np.float32)
    tgt_aligned = np.zeros(n, dtype=np.float32)

    # Shared opening sync claps + room-bleed dialogue bursts
    clap = make_clap(sample_rate, seed=seed + 1)
    for clap_t in (2.1, 2.45):
        place_segment(ref_clean, clap, clap_t, sample_rate)
        place_segment(tgt_aligned, 0.85 * clap, clap_t, sample_rate)

    host_a_1 = make_speech_burst(1.2, sample_rate=sample_rate, base_freq=150.0, seed=seed + 10)
    host_b_1 = make_speech_burst(1.3, sample_rate=sample_rate, base_freq=220.0, seed=seed + 20)
    host_a_2 = make_speech_burst(1.0, sample_rate=sample_rate, base_freq=155.0, seed=seed + 30)

    place_segment(ref_clean, host_a_1, 3.0, sample_rate)
    place_segment(tgt_aligned, 0.18 * host_a_1, 3.0, sample_rate)  # mic bleed

    place_segment(tgt_aligned, host_b_1, 4.3, sample_rate)
    place_segment(ref_clean, 0.18 * host_b_1, 4.3, sample_rate)  # mic bleed

    place_segment(ref_clean, host_a_2, 5.7, sample_rate)
    place_segment(tgt_aligned, 0.18 * host_a_2, 5.7, sample_rate)

    # Construct shifted target signal
    shift_samples = round(shift_sec * sample_rate)
    if shift_samples > 0:
        # Target started late -> cut first shift_samples from tgt_aligned
        tgt_shifted = tgt_aligned[shift_samples:].copy()
    elif shift_samples < 0:
        # Target started early -> prepend abs(shift_samples) of quiet lead-in
        lead = np.zeros(-shift_samples, dtype=np.float32)
        tgt_shifted = np.concatenate([lead, tgt_aligned])
    else:
        tgt_shifted = tgt_aligned.copy()

    ref_noisy = ref_clean + (noise_level * rng.standard_normal(ref_clean.size)).astype(np.float32)
    tgt_noisy = tgt_shifted + (noise_level * rng.standard_normal(tgt_shifted.size)).astype(np.float32)
    return ref_noisy, tgt_noisy
