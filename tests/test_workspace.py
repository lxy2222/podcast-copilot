"""Unit tests for non-destructive per-episode workspace management."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from podcast_copilot.workspace import EpisodeWorkspace


def test_workspace_creation_and_non_destructive_input_registration(tmp_path: Path) -> None:
    source_dir = tmp_path / "raw_recordings"
    source_dir.mkdir()
    raw_audio = source_dir / "host_a.wav"
    original_bytes = b"RIFF....WAVEfmt dummy-audio-bytes-do-not-modify"
    raw_audio.write_bytes(original_bytes)
    original_mtime_ns = raw_audio.stat().st_mtime_ns

    ws = EpisodeWorkspace.create(
        workspace_root=tmp_path / "workspace",
        episode_id="ep04_test",
        profile_id="richang_chongqi",
        instruction="降噪并标注删除片段",
    )

    assert ws.root_dir == (tmp_path / "workspace" / "ep04_test").resolve()
    assert ws.input_dir.is_dir()
    assert ws.artifacts_dir.is_dir()
    assert ws.logs_dir.is_dir()
    assert ws.manifest_path.is_file()

    record = ws.register_input_track(raw_audio, speaker_hint="小宇")
    assert record.track_id == "track_01"
    assert record.speaker_hint == "小宇"
    assert record.size_bytes == len(original_bytes)
    assert record.sha256 is not None

    # Original audio file must remain completely untouched
    assert raw_audio.read_bytes() == original_bytes
    assert raw_audio.stat().st_mtime_ns == original_mtime_ns
    assert ws.verify_inputs_unmodified() is True

    # Write guard checks
    assert ws.is_path_writable(raw_audio) is False
    assert ws.is_path_writable(tmp_path / "outside.txt") is False
    artifact_file = ws.artifact_path("labels/ep04_labels.txt")
    assert ws.is_path_writable(artifact_file) is True

    # Artifact registration & persistence reload
    artifact_file.write_text("0.000\t10.000\t[KEEP] intro\n", encoding="utf-8")
    ws.register_artifact("audacity_labels", artifact_file)

    reloaded = EpisodeWorkspace.open(ws.root_dir)
    assert reloaded.episode_id == "ep04_test"
    assert reloaded.manifest.profile_id == "richang_chongqi"
    assert len(reloaded.manifest.tracks) == 1
    assert reloaded.manifest.artifacts["audacity_labels"] == "artifacts/labels/ep04_labels.txt"

    # Trace file contains valid JSONL events
    trace_lines = [
        json.loads(line)
        for line in ws.trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    events = [item["event"] for item in trace_lines]
    assert events == ["workspace_created", "input_registered", "artifact_registered"]


def test_workspace_blocks_path_traversal_and_invalid_ids(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        EpisodeWorkspace.create(tmp_path / "workspace", episode_id="../escape")

    ws = EpisodeWorkspace.create(tmp_path / "workspace", episode_id="ep_safe")
    with pytest.raises(ValueError):
        ws.artifact_path("../input/manifest.json")

    with pytest.raises(ValueError):
        ws.register_artifact("bad", tmp_path / "outside.wav")


def test_verify_inputs_detects_external_modification(tmp_path: Path) -> None:
    raw = tmp_path / "track.wav"
    raw.write_bytes(b"initial-content")

    ws = EpisodeWorkspace.create(tmp_path / "workspace", episode_id="ep_tamper")
    ws.register_input_track(raw)
    assert ws.verify_inputs_unmodified() is True

    raw.write_bytes(b"changed-content")
    assert ws.verify_inputs_unmodified() is False
