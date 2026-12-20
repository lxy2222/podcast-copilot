"""Unit tests for ToolRegistry, BaseTool protocol, and sandboxed BashTool."""

from __future__ import annotations

import json
from pathlib import Path

from podcast_copilot.config import Settings
from podcast_copilot.tools.base import ToolContext, ToolRegistry
from podcast_copilot.tools.bash import BashTool
from podcast_copilot.workspace import EpisodeWorkspace


def _make_ctx(tmp_path: Path) -> tuple[ToolContext, Path]:
    raw_audio = tmp_path / "raw_host.wav"
    raw_audio.write_bytes(b"original-source-bytes")
    ws = EpisodeWorkspace.create(tmp_path / "workspace", episode_id="ep_bash_test")
    ws.register_input_track(raw_audio, speaker_hint="host")
    settings = Settings(_env_file=None, bash_timeout_sec=10)
    return ToolContext(workspace=ws, settings=settings), raw_audio


def test_tool_registry_exports_openai_schema_and_invokes(tmp_path: Path) -> None:
    ctx, _ = _make_ctx(tmp_path)
    registry = ToolRegistry()
    registry.register(BashTool())

    schemas = registry.openai_schemas()
    assert len(schemas) == 1
    assert schemas[0]["type"] == "function"
    assert schemas[0]["function"]["name"] == "bash"
    assert "command" in schemas[0]["function"]["parameters"]["properties"]

    res = registry.invoke("bash", {"command": "echo hello-copilot"}, ctx)
    assert res.ok is True
    assert "hello-copilot" in res.data["stdout"]
    assert res.data["cwd"] == str(ctx.workspace.artifacts_dir)

    missing = registry.invoke("nonexistent_tool", {}, ctx)
    assert missing.ok is False
    assert missing.error is not None

    # Verify trace recorded tool calls
    events = [
        json.loads(line)["event"]
        for line in ctx.workspace.trace_path.read_text(encoding="utf-8").splitlines()
    ]
    assert events.count("tool_call") == 2


def test_bash_blocks_dangerous_and_protected_source_mutations(tmp_path: Path) -> None:
    ctx, raw_audio = _make_ctx(tmp_path)
    tool = BashTool()

    res_root_rm = tool.run({"command": "rm -rf /"}, ctx)
    assert res_root_rm.ok is False
    assert "Blocked dangerous" in (res_root_rm.error or "")

    res_protect = tool.run({"command": f"rm {raw_audio}"}, ctx)
    assert res_protect.ok is False
    assert "protected source file" in (res_protect.error or "")
    assert raw_audio.exists()

    res_escape = tool.run({"command": "pwd", "working_dir": str(tmp_path)}, ctx)
    assert res_escape.ok is False
    assert "must stay within" in (res_escape.error or "")


def test_bash_enforces_timeout(tmp_path: Path) -> None:
    ctx, _ = _make_ctx(tmp_path)
    tool = BashTool()
    res = tool.run({"command": "sleep 3", "timeout_sec": 1}, ctx)
    assert res.ok is False
    assert res.data.get("timed_out") is True
