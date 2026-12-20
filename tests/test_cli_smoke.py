"""Smoke tests for the podcast-copilot CLI entrypoint."""

from __future__ import annotations

from typer.testing import CliRunner

from podcast_copilot import __version__
from podcast_copilot.cli import app

runner = CliRunner()


def test_cli_help_and_version() -> None:
    help_res = runner.invoke(app, ["--help"])
    assert help_res.exit_code == 0
    assert "podcast-copilot" in help_res.output or "AI Podcast Editing Agent" in help_res.output
    assert "run" in help_res.output
    assert "profile" in help_res.output
    assert "tools" in help_res.output

    ver_res = runner.invoke(app, ["version"])
    assert ver_res.exit_code == 0
    assert __version__ in ver_res.output


def test_cli_info_command() -> None:
    res = runner.invoke(app, ["info"])
    assert res.exit_code == 0
    assert "workspace_root:" in res.output
    assert "ffmpeg:" in res.output
    assert "ffprobe:" in res.output
