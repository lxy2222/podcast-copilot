"""Sandboxed bash execution tool with workspace boundary and safety checks."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from pydantic import BaseModel, Field

from podcast_copilot.tools.base import BaseTool, ToolContext, ToolResult

_MAX_OUTPUT_CHARS = 8000

_BLOCKED_COMMAND_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+(/|~|\$HOME|\*)"), "recursive force delete"),
    (re.compile(r"\brm\s+-[a-zA-Z]*f[a-zA-Z]*r[a-zA-Z]*\s+(/|~|\$HOME|\*)"), "recursive force delete"),
    (re.compile(r"\bmkfs(\.\w+)?\b"), "filesystem formatting"),
    (re.compile(r"\bdd\s+if="), "raw disk write"),
    (re.compile(r":\(\)\s*\{\s*:\|:\s*&\s*\}\s*;"), "fork bomb"),
    (re.compile(r"\b(shutdown|reboot|halt|poweroff)\b"), "system power command"),
    (re.compile(r"\bchmod\s+-R\s+777\s+/"), "root permission change"),
]

_MUTATING_CMD_PATTERN = re.compile(
    r"(^|[;&|]\s*)(rm|mv|truncate|shred)\b|(\s>>?\s)|(\bsed\s+-i\b)"
)


def _truncate(text: str, max_chars: int = _MAX_OUTPUT_CHARS) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    head = text[:max_chars]
    return f"{head}\n...[truncated {len(text) - max_chars} chars]", True


def _check_command_safety(command: str, protected_paths: list[Path]) -> str | None:
    stripped = command.strip()
    if not stripped:
        return "Command must not be empty."

    for pattern, reason in _BLOCKED_COMMAND_PATTERNS:
        if pattern.search(stripped):
            return f"Blocked dangerous shell pattern ({reason})."

    # Protect registered read-only original input files from mutation/deletion
    if _MUTATING_CMD_PATTERN.search(stripped):
        for protected in protected_paths:
            p_str = str(protected)
            if p_str in stripped or protected.name in stripped:
                return (
                    f"Blocked potentially mutating command referencing protected source file: "
                    f"{protected.name}"
                )

    return None


class BashArgs(BaseModel):
    """Arguments for the sandboxed bash tool."""

    command: str = Field(..., description="Shell command to execute inside the workspace.")
    timeout_sec: int | None = Field(
        default=None,
        ge=1,
        le=1800,
        description="Optional execution timeout in seconds.",
    )
    working_dir: str | None = Field(
        default=None,
        description=(
            "Optional working directory (must remain within the current episode workspace). "
            "Defaults to the workspace artifacts directory."
        ),
    )


class BashTool(BaseTool):
    """Execute shell commands safely within the episode workspace."""

    name = "bash"
    description = (
        "Run a bounded shell command inside the episode workspace (e.g., ffprobe/ffmpeg inspection "
        "or file checks). Destructive system commands and mutations to original source audio are blocked."
    )
    args_schema = BashArgs

    def execute(self, args: BashArgs, ctx: ToolContext) -> ToolResult:  # type: ignore[override]
        protected_paths = [Path(t.original_path).resolve() for t in ctx.workspace.manifest.tracks]
        safety_err = _check_command_safety(args.command, protected_paths)
        if safety_err is not None:
            return ToolResult(
                ok=False,
                summary="Command rejected by safety guardrail.",
                error=safety_err,
            )

        cwd = self._resolve_working_dir(args.working_dir, ctx)
        if isinstance(cwd, str):
            return ToolResult(ok=False, summary="Invalid working_dir.", error=cwd)

        timeout = min(
            args.timeout_sec or ctx.settings.bash_timeout_sec,
            ctx.settings.bash_timeout_sec,
        )

        try:
            proc = subprocess.run(
                args.command,
                shell=True,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout_text = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr_text = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            out_trunc, _ = _truncate(stdout_text)
            err_trunc, _ = _truncate(stderr_text)
            return ToolResult(
                ok=False,
                summary=f"Command timed out after {timeout}s.",
                data={
                    "cwd": str(cwd),
                    "timed_out": True,
                    "stdout": out_trunc,
                    "stderr": err_trunc,
                },
                error=f"TimeoutExpired ({timeout}s)",
            )

        stdout_text, out_truncated = _truncate(proc.stdout)
        stderr_text, err_truncated = _truncate(proc.stderr)
        ok = proc.returncode == 0
        return ToolResult(
            ok=ok,
            summary=(
                f"Command succeeded (exit 0) in {cwd.name}."
                if ok
                else f"Command exited with code {proc.returncode}."
            ),
            data={
                "cwd": str(cwd),
                "exit_code": proc.returncode,
                "stdout": stdout_text,
                "stderr": stderr_text,
                "truncated": out_truncated or err_truncated,
                "timed_out": False,
            },
            error=None if ok else (stderr_text.strip() or f"Non-zero exit code: {proc.returncode}"),
        )

    @staticmethod
    def _resolve_working_dir(working_dir: str | None, ctx: ToolContext) -> Path | str:
        if working_dir is None:
            return ctx.workspace.artifacts_dir

        raw = Path(working_dir).expanduser()
        candidate = raw.resolve() if raw.is_absolute() else (ctx.workspace.root_dir / raw).resolve()
        try:
            candidate.relative_to(ctx.workspace.root_dir)
        except ValueError:
            return f"working_dir must stay within episode workspace ({ctx.workspace.root_dir}): {candidate}"

        if not candidate.is_dir():
            return f"working_dir does not exist or is not a directory: {candidate}"
        return candidate
