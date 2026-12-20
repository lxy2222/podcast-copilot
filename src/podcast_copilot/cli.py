"""Command-line interface for Podcast Copilot."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Annotated, Literal

import typer

from podcast_copilot import __version__
from podcast_copilot.agent.llm import OpenAICompatibleLLMClient
from podcast_copilot.agent.runtime import AgentGuardrailError, PodcastCopilotAgent
from podcast_copilot.config import get_settings
from podcast_copilot.inputs import normalize_audio_inputs
from podcast_copilot.memory.profile import PodcastProfile, ProfileStore
from podcast_copilot.memory.profile_sync import (
    fetch_show_metadata,
    synthesize_profile_from_metadata,
)
from podcast_copilot.tools.align import AlignTracksTool
from podcast_copilot.tools.audacity import WriteAudacityLabelsTool
from podcast_copilot.tools.base import ToolContext
from podcast_copilot.tools.bash import BashTool
from podcast_copilot.tools.denoise import DenoiseAudioTool, DenoiseLevel
from podcast_copilot.tools.inspect import InspectAudioTool
from podcast_copilot.tools.transcribe import TranscribeAudioTool
from podcast_copilot.workspace import EpisodeWorkspace

app = typer.Typer(
    name="podcast-copilot",
    help="Local-first AI Podcast Editing Agent CLI.",
    no_args_is_help=True,
)

profile_app = typer.Typer(
    name="profile",
    help="Manage podcast profiles (YAML templates and RSS/webpage sync).",
    no_args_is_help=True,
)
tools_app = typer.Typer(
    name="tools",
    help="Invoke individual audio and annotation tools directly for debugging.",
    no_args_is_help=True,
)

app.add_typer(profile_app, name="profile")
app.add_typer(tools_app, name="tools")


def _get_profile_store() -> ProfileStore:
    settings = get_settings()
    return ProfileStore(
        profiles_dir=settings.resolved_profiles_dir(),
        templates_dir=settings.resolved_templates_dir(),
    )


def _prepare_tool_context(
    raw_inputs: list[str],
    *,
    workspace_root: Path | None,
    episode_id: str | None = None,
    profile_id: str | None = None,
    instruction: str | None = None,
) -> ToolContext:
    settings = get_settings()
    ws_root = (
        workspace_root.expanduser().resolve()
        if workspace_root
        else settings.resolved_workspace_root()
    )
    normalized = normalize_audio_inputs(raw_inputs)
    ws = EpisodeWorkspace.create(
        ws_root,
        episode_id=episode_id,
        profile_id=profile_id,
        instruction=instruction,
    )
    for track in normalized.tracks:
        ws.register_input_track(track.path, speaker_hint=track.speaker_hint)
    return ToolContext(workspace=ws, settings=settings, on_progress=typer.echo)


@app.command("version")
def version_cmd() -> None:
    """Print the installed Podcast Copilot version."""
    typer.echo(f"podcast-copilot {__version__}")


@app.command("info")
def info_cmd() -> None:
    """Show resolved runtime configuration and external binary checks."""
    settings = get_settings()
    ffmpeg_path = shutil.which(settings.ffmpeg_bin) or "NOT FOUND"
    ffprobe_path = shutil.which(settings.ffprobe_bin) or "NOT FOUND"

    typer.echo(f"version:        {__version__}")
    typer.echo(f"workspace_root: {settings.resolved_workspace_root()}")
    typer.echo(f"profiles_dir:   {settings.resolved_profiles_dir()}")
    typer.echo(f"llm_model:      {settings.llm_model}")
    typer.echo(f"llm_base_url:   {settings.resolved_llm_base_url}")
    typer.echo(f"llm_api_key:    {'set' if settings.resolved_llm_api_key else 'unset'}")
    typer.echo(f"context_budget: {settings.context_max_tokens} tokens (compact at {int(settings.compact_threshold_ratio * 100)}%)")
    typer.echo(f"guardrails:     max_steps={settings.max_agent_steps}, max_tool_retries={settings.max_tool_retries}")
    typer.echo(f"asr_provider:   {settings.asr_provider} ({settings.asr_model})")
    typer.echo(f"asr_base_url:   {settings.resolved_asr_base_url}")
    typer.echo(f"asr_api_key:    {'set' if settings.resolved_asr_api_key else 'unset'}")
    typer.echo(f"ffmpeg:         {ffmpeg_path}")
    typer.echo(f"ffprobe:        {ffprobe_path}")


# === Profile subcommands ===


@profile_app.command("list")
def profile_list_cmd() -> None:
    """List saved user profiles and built-in templates."""
    store = _get_profile_store()
    avail = store.list_available()
    typer.echo("User profiles: " + (", ".join(avail["profiles"]) or "(none)"))
    typer.echo("Built-in templates: " + (", ".join(avail["templates"]) or "(none)"))


@profile_app.command("show")
def profile_show_cmd(
    name: Annotated[str, typer.Argument(help="Profile ID, template ID, or YAML path.")],
) -> None:
    """Display a loaded podcast profile summary."""
    store = _get_profile_store()
    prof = store.load(name)
    typer.echo(prof.to_prompt_summary())


@profile_app.command("init")
def profile_init_cmd(
    from_url: Annotated[
        str | None,
        typer.Option("--from-url", help="RSS feed URL or podcast webpage URL to parse."),
    ] = None,
    template: Annotated[
        str | None,
        typer.Option("--template", help="Built-in template ID (e.g. richang_chongqi, conversation)."),
    ] = None,
    name: Annotated[
        str | None,
        typer.Option("--name", help="Target profile ID slug to save under profiles/."),
    ] = None,
    use_llm: Annotated[
        bool,
        typer.Option("--llm/--no-llm", help="Use configured LLM to synthesize style rules from URL."),
    ] = True,
) -> None:
    """Initialize a new podcast profile from an RSS/webpage URL or built-in template."""
    store = _get_profile_store()
    if from_url:
        typer.echo(f"Fetching podcast metadata from: {from_url}")
        meta = fetch_show_metadata(from_url)
        llm_client = None
        if use_llm:
            settings = get_settings()
            if settings.resolved_llm_api_key:
                llm_client = OpenAICompatibleLLMClient.from_settings(settings)
        prof, notes = synthesize_profile_from_metadata(
            meta,
            llm_client=llm_client,
            profile_id=name,
        )
        saved = store.save(prof)
        for note in notes:
            typer.echo(f"- {note}")
        typer.echo(f"Saved profile to: {saved}")
        return

    if template:
        prof = store.load(template)
        if name:
            prof.id = name
        saved = store.save(prof)
        typer.echo(f"Copied template '{template}' to: {saved}")
        return

    typer.echo("Provide either --from-url <rss_or_web_url> or --template <template_id>.")
    raise typer.Exit(code=2)


@profile_app.command("sync")
def profile_sync_cmd(
    profile_name: Annotated[str, typer.Argument(help="Existing profile ID to update.")],
    url: Annotated[
        str | None,
        typer.Option("--url", help="Override RSS or webpage URL (defaults to profile source URL)."),
    ] = None,
    use_llm: Annotated[
        bool,
        typer.Option("--llm/--no-llm", help="Use LLM when updating unlocked style fields."),
    ] = True,
) -> None:
    """Incrementally update a podcast profile from RSS/webpage while protecting locked_fields."""
    store = _get_profile_store()
    existing = store.load(profile_name)
    target_url = url or existing.source.rss_url or existing.source.web_url
    if not target_url:
        typer.echo(f"Profile '{profile_name}' has no source URL. Pass --url <rss_or_web_url>.")
        raise typer.Exit(code=2)

    typer.echo(f"Syncing profile '{existing.id}' from: {target_url}")
    meta = fetch_show_metadata(target_url)
    llm_client = None
    if use_llm:
        settings = get_settings()
        if settings.resolved_llm_api_key:
            llm_client = OpenAICompatibleLLMClient.from_settings(settings)
    updated, notes = synthesize_profile_from_metadata(
        meta,
        llm_client=llm_client,
        existing=existing,
    )
    saved = store.save(updated)
    for note in notes:
        typer.echo(f"- {note}")
    typer.echo(f"Updated profile saved to: {saved}")


# === Direct tool subcommands ===


@tools_app.command("inspect")
def tools_inspect_cmd(
    inputs: Annotated[
        list[str],
        typer.Argument(help="Audio file(s), speaker=path pairs, or directory."),
    ],
    workspace_root: Annotated[
        Path | None,
        typer.Option("--workspace-root", help="Override workspace root directory."),
    ] = None,
) -> None:
    """Inspect audio input(s) to classify single-track vs multi-track topology."""
    ctx = _prepare_tool_context(inputs, workspace_root=workspace_root)
    result = InspectAudioTool().run({}, ctx)
    typer.echo(json.dumps(result.model_dump(exclude_none=True), indent=2, ensure_ascii=False))
    typer.echo(f"\nWorkspace: {ctx.workspace.root_dir}")
    if not result.ok:
        raise typer.Exit(code=1)


@tools_app.command("align")
def tools_align_cmd(
    inputs: Annotated[
        list[str],
        typer.Argument(help="Two or more audio files, speaker=path pairs, or directory."),
    ],
    max_offset: Annotated[
        float,
        typer.Option("--max-offset", help="Maximum search offset in seconds."),
    ] = 30.0,
    preview_mix: Annotated[
        bool,
        typer.Option("--preview-mix/--no-preview-mix", help="Render aligned preview mix WAV."),
    ] = True,
    workspace_root: Annotated[
        Path | None,
        typer.Option("--workspace-root", help="Override workspace root directory."),
    ] = None,
) -> None:
    """Align multi-track audio files onto a unified timeline."""
    ctx = _prepare_tool_context(inputs, workspace_root=workspace_root)
    result = AlignTracksTool().run(
        {"max_offset_sec": max_offset, "create_preview_mix": preview_mix},
        ctx,
    )
    typer.echo(json.dumps(result.model_dump(exclude_none=True), indent=2, ensure_ascii=False))
    typer.echo(f"\nWorkspace: {ctx.workspace.root_dir}")
    if not result.ok:
        raise typer.Exit(code=1)


@tools_app.command("denoise")
def tools_denoise_cmd(
    inputs: Annotated[
        list[str],
        typer.Argument(help="Audio file(s), speaker=path pairs, or directory."),
    ],
    level: Annotated[
        DenoiseLevel,
        typer.Option("--level", help="Denoise strength: gentle, standard, or strong."),
    ] = "gentle",
    normalize: Annotated[
        bool,
        typer.Option("--normalize/--no-normalize", help="Apply EBU R128 loudnorm."),
    ] = True,
    workspace_root: Annotated[
        Path | None,
        typer.Option("--workspace-root", help="Override workspace root directory."),
    ] = None,
) -> None:
    """Run non-destructive audio denoising and optional loudness normalization."""
    ctx = _prepare_tool_context(inputs, workspace_root=workspace_root)
    result = DenoiseAudioTool().run(
        {"level": level, "normalize_loudness": normalize},
        ctx,
    )
    typer.echo(json.dumps(result.model_dump(exclude_none=True), indent=2, ensure_ascii=False))
    typer.echo(f"\nWorkspace: {ctx.workspace.root_dir}")
    if not result.ok:
        raise typer.Exit(code=1)


@tools_app.command("transcribe")
def tools_transcribe_cmd(
    inputs: Annotated[
        list[str],
        typer.Argument(help="Audio file(s), speaker=path pairs, or directory."),
    ],
    mode: Annotated[
        Literal["auto", "per_track", "mixed"],
        typer.Option("--mode", help="Transcription mode: auto, per_track, or mixed."),
    ] = "auto",
    language: Annotated[
        str | None,
        typer.Option("--language", help="Optional BCP-47 language hint (e.g. zh, en)."),
    ] = None,
    workspace_root: Annotated[
        Path | None,
        typer.Option("--workspace-root", help="Override workspace root directory."),
    ] = None,
) -> None:
    """Transcribe audio file(s) using the configured ASR provider."""
    ctx = _prepare_tool_context(inputs, workspace_root=workspace_root)
    result = TranscribeAudioTool().run({"mode": mode, "language": language}, ctx)
    typer.echo(json.dumps(result.model_dump(exclude_none=True), indent=2, ensure_ascii=False))
    typer.echo(f"\nWorkspace: {ctx.workspace.root_dir}")
    if not result.ok:
        raise typer.Exit(code=1)


@tools_app.command("labels")
def tools_labels_cmd(
    transcript_json: Annotated[
        Path,
        typer.Argument(help="Path to an existing transcript.json file."),
    ],
    instruction: Annotated[
        str,
        typer.Option("-m", "--message", help="Editing instruction for KEEP/DEL annotation."),
    ] = "请标注需要删除的废段和值得保留的精彩片段",
    profile: Annotated[
        str | None,
        typer.Option("--profile", help="Optional podcast profile ID or YAML path."),
    ] = None,
    workspace_root: Annotated[
        Path | None,
        typer.Option("--workspace-root", help="Override workspace root directory."),
    ] = None,
) -> None:
    """Generate Audacity KEEP/DEL labels directly from an existing transcript.json."""
    settings = get_settings()
    ws_root = (
        workspace_root.expanduser().resolve()
        if workspace_root
        else settings.resolved_workspace_root()
    )
    loaded_profile: PodcastProfile | None = None
    if profile:
        loaded_profile = _get_profile_store().load(profile)
    ws = EpisodeWorkspace.create(
        ws_root,
        profile_id=loaded_profile.id if loaded_profile else None,
        instruction=instruction,
    )
    ctx = ToolContext(workspace=ws, settings=settings, on_progress=typer.echo)
    result = WriteAudacityLabelsTool(profile=loaded_profile).run(
        {
            "auto_analyze": True,
            "transcript_path": str(transcript_json.expanduser().resolve()),
            "instruction": instruction,
        },
        ctx,
    )
    typer.echo(json.dumps(result.model_dump(exclude_none=True), indent=2, ensure_ascii=False))
    typer.echo(f"\nWorkspace: {ctx.workspace.root_dir}")
    if not result.ok:
        raise typer.Exit(code=1)


@tools_app.command("bash")
def tools_bash_cmd(
    command: Annotated[str, typer.Argument(help="Shell command to execute inside workspace.")],
    workspace_root: Annotated[
        Path | None,
        typer.Option("--workspace-root", help="Override workspace root directory."),
    ] = None,
) -> None:
    """Run a sandboxed shell command inside a fresh episode workspace."""
    settings = get_settings()
    ws_root = (
        workspace_root.expanduser().resolve()
        if workspace_root
        else settings.resolved_workspace_root()
    )
    ws = EpisodeWorkspace.create(ws_root)
    ctx = ToolContext(workspace=ws, settings=settings)
    result = BashTool().run({"command": command}, ctx)
    typer.echo(json.dumps(result.model_dump(exclude_none=True), indent=2, ensure_ascii=False))
    if not result.ok:
        raise typer.Exit(code=1)


# === Main Agent run command ===


@app.command("run")
def run_cmd(
    inputs: Annotated[
        list[str],
        typer.Argument(
            help="Audio file(s), speaker=path pairs, or a directory containing episode audio.",
        ),
    ],
    message: Annotated[
        str,
        typer.Option(
            "-m",
            "--message",
            help="Natural-language editing instruction for this episode.",
        ),
    ],
    profile: Annotated[
        str | None,
        typer.Option(
            "--profile",
            help="Podcast profile ID, built-in template ID, or YAML path.",
        ),
    ] = None,
    max_steps: Annotated[
        int | None,
        typer.Option("--max-steps", help="Override maximum Agent tool-calling steps."),
    ] = None,
    max_tool_retries: Annotated[
        int | None,
        typer.Option(
            "--max-tool-retries",
            help="Override maximum consecutive retries per failing tool (default: 3).",
        ),
    ] = None,
    max_context_tokens: Annotated[
        int | None,
        typer.Option(
            "--max-context-tokens",
            help="Override context token budget before automatic conversation compaction triggers.",
        ),
    ] = None,
    workspace_root: Annotated[
        Path | None,
        typer.Option(
            "--workspace-root",
            help="Override the root directory for episode workspaces.",
        ),
    ] = None,
) -> None:
    """Run the Podcast Copilot Agent end-to-end on single-track or multi-track audio."""
    loaded_profile: PodcastProfile | None = None
    if profile:
        loaded_profile = _get_profile_store().load(profile)

    ctx = _prepare_tool_context(
        inputs,
        workspace_root=workspace_root,
        profile_id=loaded_profile.id if loaded_profile else None,
        instruction=message,
    )
    typer.echo(f"Workspace: {ctx.workspace.root_dir}")
    if loaded_profile:
        typer.echo(f"Profile:   {loaded_profile.name} ({loaded_profile.id})")

    agent = PodcastCopilotAgent(settings=ctx.settings, profile=loaded_profile)
    try:
        result = agent.run(
            workspace=ctx.workspace,
            instruction=message,
            max_steps=max_steps,
            max_tool_retries=max_tool_retries,
            max_context_tokens=max_context_tokens,
            on_event=typer.echo,
        )
    except AgentGuardrailError as exc:
        typer.echo(f"\n[ERROR] {exc}", err=True)
        typer.echo(f"Workspace: {ctx.workspace.root_dir}", err=True)
        typer.echo(f"Trace:     {ctx.workspace.trace_path}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo("\n=== Podcast Copilot Final Report ===")
    typer.echo(result.final_message)
    typer.echo(f"\nEpisode ID:        {result.episode_id}")
    typer.echo(f"Workspace:         {result.workspace_dir}")
    typer.echo(f"Tools Executed:    {len(result.tool_calls)} (planned: {result.planned_tool_count})")
    typer.echo(f"Compactions:       {result.compaction_count}")
    typer.echo(f"Inputs Unmodified: {result.inputs_unmodified}")
    if result.artifacts:
        typer.echo("Artifacts:")
        for key, rel in result.artifacts.items():
            typer.echo(f"  - {key}: {Path(result.workspace_dir) / rel}")

    if not result.completed_cleanly:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
