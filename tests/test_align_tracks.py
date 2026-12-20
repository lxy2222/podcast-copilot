"""Unit tests for multi-track audio alignment (align_tracks)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from podcast_copilot.config import Settings
from podcast_copilot.tools.align import AlignTracksTool
from podcast_copilot.tools.base import ToolContext
from podcast_copilot.tools.inspect import probe_audio_file
from podcast_copilot.workspace import EpisodeWorkspace
from tests.audio_helpers import make_offset_multitrack_pair, write_wav


def test_align_tracks_recovers_positive_and_negative_offsets(tmp_path: Path) -> None:
    sr = 16000
    settings = Settings(_env_file=None)
    tool = AlignTracksTool()

    for label, true_shift in [("late_pos", 1.75), ("early_neg", -1.25)]:
        ref_sig, tgt_sig = make_offset_multitrack_pair(
            shift_sec=true_shift,
            duration_sec=7.0,
            sample_rate=sr,
            noise_level=0.01,
            seed=11,
        )
        ref_path = write_wav(tmp_path / f"{label}_a.wav", ref_sig, sr)
        tgt_path = write_wav(tmp_path / f"{label}_b.wav", tgt_sig, sr)

        ws = EpisodeWorkspace.create(tmp_path / "ws", episode_id=f"ep_{label}")
        ws.register_input_track(ref_path, speaker_hint="小宇")
        ws.register_input_track(tgt_path, speaker_hint="储储")

        res = tool.run({"max_offset_sec": 10.0, "create_preview_mix": True}, ToolContext(ws, settings))
        assert res.ok is True
        assert res.data["has_low_confidence"] is False

        tgt_result = res.data["tracks"][1]
        assert abs(tgt_result["shift_sec"] - true_shift) < 0.02, (
            f"Expected shift ~{true_shift}s, got {tgt_result['shift_sec']}s"
        )
        assert tgt_result["confidence"] >= 0.5

        aligned_a = Path(res.data["tracks"][0]["aligned_path"])
        aligned_b = Path(tgt_result["aligned_path"])
        preview = Path(res.data["preview_mix_path"])
        assert aligned_a.is_file() and aligned_b.is_file() and preview.is_file()

        # Both aligned tracks share the same unified timeline duration
        dur_a = probe_audio_file(aligned_a).duration_sec
        dur_b = probe_audio_file(aligned_b).duration_sec
        assert abs(dur_a - dur_b) < 0.02
        assert ws.verify_inputs_unmodified() is True


def test_align_tracks_supports_manual_override_and_flags_uncorrelated_audio(tmp_path: Path) -> None:
    sr = 16000
    rng = np.random.default_rng(99)
    a_path = write_wav(tmp_path / "rand_a.wav", (0.2 * rng.standard_normal(sr * 3)).astype(np.float32), sr)
    b_path = write_wav(tmp_path / "rand_b.wav", (0.2 * rng.standard_normal(sr * 3)).astype(np.float32), sr)

    settings = Settings(_env_file=None)
    tool = AlignTracksTool()

    ws1 = EpisodeWorkspace.create(tmp_path / "ws", episode_id="ep_uncorr")
    ws1.register_input_track(a_path)
    ws1.register_input_track(b_path)
    res_uncorr = tool.run({"max_offset_sec": 2.0, "create_preview_mix": False}, ToolContext(ws1, settings))
    assert res_uncorr.ok is True
    assert res_uncorr.data["has_low_confidence"] is True

    ws2 = EpisodeWorkspace.create(tmp_path / "ws", episode_id="ep_manual")
    ws2.register_input_track(a_path)
    ws2.register_input_track(b_path)
    res_manual = tool.run(
        {"manual_offsets": {"rand_b.wav": 0.65}, "create_preview_mix": False},
        ToolContext(ws2, settings),
    )
    assert res_manual.ok is True
    assert res_manual.data["tracks"][1]["shift_sec"] == 0.65
    assert res_manual.data["tracks"][1]["method"] == "manual_override"
    assert res_manual.data["has_low_confidence"] is False


def test_align_tracks_recovers_remote_headphone_turn_taking_without_bleed(tmp_path: Path) -> None:
    """Simulate two remote hosts wearing headphones (zero acoustic bleed, aperiodic conversation turns)."""
    from tests.audio_helpers import make_speech_burst, place_segment

    sr = 8000
    duration = 120.0
    rng = np.random.default_rng(77)
    n = round(duration * sr)
    host_a = (0.002 * rng.standard_normal(n)).astype(np.float32)
    host_b_synced = (0.002 * rng.standard_normal(n)).astype(np.float32)

    # Aperiodic podcast turns (mix of quick reactions and longer monologues) with ZERO mic bleed
    turns = [
        ("A", 1.0, 9.5),
        ("B", 10.7, 1.4),
        ("A", 12.3, 4.8),
        ("B", 17.3, 13.0),
        ("A", 30.6, 2.1),
        ("B", 33.0, 6.4),
        ("A", 39.7, 14.5),
        ("B", 54.5, 3.2),
        ("A", 58.0, 1.8),
        ("B", 60.1, 11.2),
        ("A", 71.6, 5.5),
        ("B", 77.4, 2.0),
        ("A", 79.8, 12.8),
        ("B", 93.0, 8.6),
        ("A", 102.0, 3.4),
        ("B", 105.7, 10.5),
    ]
    for idx, (who, start, length) in enumerate(turns):
        seg = make_speech_burst(length, sample_rate=sr, base_freq=145.0 if who == "A" else 235.0, seed=100 + idx)
        if who == "A":
            place_segment(host_a, seg, start, sr)
        else:
            place_segment(host_b_synced, seg, start, sr)

    true_shift = 3.20
    host_b_late = host_b_synced[round(true_shift * sr) :].copy()

    a_path = write_wav(tmp_path / "remote_a.wav", host_a, sr)
    b_path = write_wav(tmp_path / "remote_b.wav", host_b_late, sr)

    ws = EpisodeWorkspace.create(tmp_path / "ws", episode_id="ep_remote_vad")
    ws.register_input_track(a_path, speaker_hint="小宇")
    ws.register_input_track(b_path, speaker_hint="储储")

    res = AlignTracksTool().run(
        {"max_offset_sec": 15.0, "create_preview_mix": False},
        ToolContext(ws, Settings(_env_file=None)),
    )
    assert res.ok is True
    tgt = res.data["tracks"][1]
    assert tgt["method"] == "vad_turn_taking"
    assert abs(tgt["shift_sec"] - true_shift) < 0.25, f"Expected ~{true_shift}s, got {tgt['shift_sec']}s"
    assert res.data["has_low_confidence"] is False
