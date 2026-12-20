"""Unit tests for CLI audio input normalization and inspect_audio tool."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from podcast_copilot.config import Settings
from podcast_copilot.inputs import normalize_audio_inputs
from podcast_copilot.tools.base import ToolContext
from podcast_copilot.tools.inspect import InspectAudioTool
from podcast_copilot.workspace import EpisodeWorkspace
from tests.audio_helpers import make_speech_burst, write_wav


def test_normalize_single_multi_speaker_and_directory(tmp_path: Path) -> None:
    sr = 16000
    a = write_wav(tmp_path / "xiaoyu.wav", make_speech_burst(0.5, sample_rate=sr, seed=1), sr)
    b = write_wav(tmp_path / "chuchu.wav", make_speech_burst(0.5, sample_rate=sr, seed=2), sr)
    (tmp_path / ".DS_Store").write_bytes(b"ignored")
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")

    single = normalize_audio_inputs([str(a)])
    assert single.source_mode == "single_file"
    assert len(single.tracks) == 1
    assert single.tracks[0].speaker_hint == "xiaoyu"

    multi = normalize_audio_inputs([f"小宇={a}", f"储储={b}"])
    assert multi.source_mode == "multi_file"
    assert [t.speaker_hint for t in multi.tracks] == ["小宇", "储储"]

    folder = normalize_audio_inputs([str(tmp_path)])
    assert folder.source_mode == "directory"
    assert [t.path.name for t in folder.tracks] == ["chuchu.wav", "xiaoyu.wav"]

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No supported audio files"):
        normalize_audio_inputs([str(empty_dir)])


def test_inspect_audio_classifies_single_multi_and_split_stereo(tmp_path: Path) -> None:
    sr = 16000
    settings = Settings(_env_file=None)
    tool = InspectAudioTool()

    # 1. Single mono track -> skip alignment
    mono_wav = write_wav(tmp_path / "solo.wav", make_speech_burst(1.2, sample_rate=sr, seed=3), sr)
    ws1 = EpisodeWorkspace.create(tmp_path / "ws", episode_id="ep_single")
    ws1.register_input_track(mono_wav, speaker_hint="solo")
    res1 = tool.run({}, ToolContext(workspace=ws1, settings=settings))
    assert res1.ok is True
    assert res1.data["track_mode"] == "single_track"
    assert res1.data["needs_alignment"] is False
    assert abs(res1.data["tracks"][0]["duration_sec"] - 1.2) < 0.05

    # 2. Multi-file tracks -> needs alignment
    track_b = write_wav(tmp_path / "guest.wav", make_speech_burst(1.4, sample_rate=sr, seed=4), sr)
    ws2 = EpisodeWorkspace.create(tmp_path / "ws", episode_id="ep_multi")
    ws2.register_input_track(mono_wav, speaker_hint="host")
    ws2.register_input_track(track_b, speaker_hint="guest")
    res2 = tool.run({}, ToolContext(workspace=ws2, settings=settings))
    assert res2.ok is True
    assert res2.data["track_mode"] == "multi_file_tracks"
    assert res2.data["needs_alignment"] is True
    assert res2.data["track_count"] == 2

    # 3. Single stereo file with independent L/R hosts -> split stereo, no time alignment needed
    n = sr * 2
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)
    left[:sr] = make_speech_burst(1.0, sample_rate=sr, base_freq=140.0, seed=5)
    right[sr:] = make_speech_burst(1.0, sample_rate=sr, base_freq=230.0, seed=6)
    split_wav = write_wav(tmp_path / "split_stereo.wav", np.stack([left, right], axis=1), sr)
    ws3 = EpisodeWorkspace.create(tmp_path / "ws", episode_id="ep_split")
    ws3.register_input_track(split_wav)
    res3 = tool.run({}, ToolContext(workspace=ws3, settings=settings))
    assert res3.ok is True
    assert res3.data["track_mode"] == "single_file_split_stereo"
    assert res3.data["needs_alignment"] is False
