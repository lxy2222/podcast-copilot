"""Non-destructive per-episode workspace management."""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def generate_episode_id(prefix: str = "ep") -> str:
    """Generate a collision-resistant, human-sortable episode workspace ID."""
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"{prefix}_{ts}_{suffix}"


class InputTrackRecord(BaseModel):
    """Read-only reference to an original source audio file."""

    track_id: str
    original_path: str
    speaker_hint: str | None = None
    size_bytes: int
    sha256: str | None = None
    registered_at: str = Field(default_factory=_utc_now_iso)


class EpisodeManifest(BaseModel):
    """Metadata persisted at workspace/<episode_id>/input/manifest.json."""

    episode_id: str
    created_at: str = Field(default_factory=_utc_now_iso)
    profile_id: str | None = None
    instruction: str | None = None
    tracks: list[InputTrackRecord] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)


class EpisodeWorkspace:
    """Manages an isolated, non-destructive workspace for a single episode run.

    Layout:
        <workspace_root>/<episode_id>/
            input/
                manifest.json   # read-only references to original audio files
            artifacts/          # all derived audio, transcripts, EDL, labels
            logs/
                trace.jsonl     # append-only structured execution trace
    """

    def __init__(self, root_dir: Path, manifest: EpisodeManifest) -> None:
        self.root_dir = root_dir.resolve()
        self.input_dir = self.root_dir / "input"
        self.artifacts_dir = self.root_dir / "artifacts"
        self.logs_dir = self.root_dir / "logs"
        self.manifest_path = self.input_dir / "manifest.json"
        self.trace_path = self.logs_dir / "trace.jsonl"
        self.manifest = manifest

    @property
    def episode_id(self) -> str:
        return self.manifest.episode_id

    @classmethod
    def create(
        cls,
        workspace_root: Path,
        episode_id: str | None = None,
        profile_id: str | None = None,
        instruction: str | None = None,
    ) -> EpisodeWorkspace:
        """Create a new isolated episode workspace directory and manifest."""
        ep_id = episode_id or generate_episode_id()
        if "/" in ep_id or "\\" in ep_id or ".." in ep_id:
            raise ValueError(f"Invalid episode_id: {ep_id!r}")

        ep_root = (workspace_root.resolve() / ep_id).resolve()
        if ep_root.exists():
            raise FileExistsError(f"Episode workspace already exists: {ep_root}")

        (ep_root / "input").mkdir(parents=True, exist_ok=False)
        (ep_root / "artifacts").mkdir(parents=True, exist_ok=False)
        (ep_root / "logs").mkdir(parents=True, exist_ok=False)

        manifest = EpisodeManifest(
            episode_id=ep_id,
            profile_id=profile_id,
            instruction=instruction,
        )
        ws = cls(root_dir=ep_root, manifest=manifest)
        ws.save_manifest()
        ws.append_trace(
            "workspace_created",
            {"episode_id": ep_id, "profile_id": profile_id},
        )
        return ws

    @classmethod
    def open(cls, episode_dir: Path) -> EpisodeWorkspace:
        """Open an existing episode workspace from disk."""
        ep_root = episode_dir.resolve()
        manifest_path = ep_root / "input" / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Workspace manifest not found: {manifest_path}")
        manifest = EpisodeManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        return cls(root_dir=ep_root, manifest=manifest)

    def save_manifest(self) -> None:
        """Persist current manifest JSON to input/manifest.json."""
        self.manifest_path.write_text(
            self.manifest.model_dump_json(indent=2),
            encoding="utf-8",
        )

    def register_input_track(
        self,
        source_path: Path,
        speaker_hint: str | None = None,
        compute_hash: bool = True,
    ) -> InputTrackRecord:
        """Register an original audio file as a read-only reference.

        Never copies, renames, or mutates the source file.
        """
        resolved = source_path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Source audio file not found: {resolved}")

        track_id = f"track_{len(self.manifest.tracks) + 1:02d}"
        stat = resolved.stat()
        record = InputTrackRecord(
            track_id=track_id,
            original_path=str(resolved),
            speaker_hint=speaker_hint,
            size_bytes=stat.st_size,
            sha256=_sha256_file(resolved) if compute_hash else None,
        )
        self.manifest.tracks.append(record)
        self.save_manifest()
        self.append_trace(
            "input_registered",
            {
                "track_id": record.track_id,
                "original_path": record.original_path,
                "speaker_hint": record.speaker_hint,
                "size_bytes": record.size_bytes,
            },
        )
        return record

    def artifact_path(self, relative_name: str) -> Path:
        """Return a safe absolute path inside artifacts/, blocking path traversal."""
        if not relative_name or relative_name.strip() == "":
            raise ValueError("Artifact name must not be empty.")
        candidate = (self.artifacts_dir / relative_name).resolve()
        try:
            candidate.relative_to(self.artifacts_dir.resolve())
        except ValueError as exc:
            raise ValueError(
                f"Artifact path escapes workspace artifacts directory: {relative_name!r}"
            ) from exc
        candidate.parent.mkdir(parents=True, exist_ok=True)
        return candidate

    def register_artifact(self, key: str, path: Path) -> Path:
        """Record a generated artifact inside the workspace manifest."""
        resolved = path.resolve()
        try:
            rel = resolved.relative_to(self.root_dir)
        except ValueError as exc:
            raise ValueError(
                f"Artifact must live inside episode workspace ({self.root_dir}): {resolved}"
            ) from exc

        self.manifest.artifacts[key] = str(rel)
        self.save_manifest()
        self.append_trace("artifact_registered", {"key": key, "relative_path": str(rel)})
        return resolved

    def append_trace(self, event_type: str, payload: dict[str, Any] | None = None) -> None:
        """Append a structured JSON event line to logs/trace.jsonl."""
        entry = {
            "timestamp": _utc_now_iso(),
            "event": event_type,
            "payload": payload or {},
        }
        with self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def is_path_writable(self, target_path: Path) -> bool:
        """Check whether target_path is safely writable inside this episode workspace.

        Registered original input paths and paths outside the workspace are rejected.
        """
        resolved = target_path.expanduser().resolve()
        protected_inputs = {Path(t.original_path).resolve() for t in self.manifest.tracks}
        if resolved in protected_inputs:
            return False
        try:
            resolved.relative_to(self.root_dir)
            return True
        except ValueError:
            return False

    def verify_inputs_unmodified(self) -> bool:
        """Verify that every registered original source file matches its initial size and hash."""
        for track in self.manifest.tracks:
            src = Path(track.original_path)
            if not src.is_file():
                return False
            if src.stat().st_size != track.size_bytes:
                return False
            if track.sha256 is not None and _sha256_file(src) != track.sha256:
                return False
        return True
