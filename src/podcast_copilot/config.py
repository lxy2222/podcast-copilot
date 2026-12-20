"""Application settings loaded from environment variables and .env files."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_LLM_BASE_URL = "https://api.deepseek.com"
DEFAULT_LLM_MODEL = "deepseek-chat"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_MINIMAX_BASE_URL = "https://api.minimax.cn"


class Settings(BaseSettings):
    """Runtime configuration for Podcast Copilot.

    Supports concise top-level env vars (`LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`,
    `ASR_*`) as well as `PODCAST_COPILOT_*` prefixed variables and `.env` files.
    """

    model_config = SettingsConfigDict(
        env_prefix="PODCAST_COPILOT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    # LLM configuration
    llm_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "LLM_API_KEY",
            "PODCAST_COPILOT_LLM_API_KEY",
            "OPENAI_API_KEY",
        ),
        description="API key for the LLM provider.",
    )
    llm_base_url: str = Field(
        default=DEFAULT_LLM_BASE_URL,
        validation_alias=AliasChoices(
            "LLM_BASE_URL",
            "PODCAST_COPILOT_LLM_BASE_URL",
        ),
        description="Base URL for an OpenAI-compatible LLM endpoint.",
    )
    llm_model: str = Field(
        default=DEFAULT_LLM_MODEL,
        validation_alias=AliasChoices(
            "LLM_MODEL",
            "PODCAST_COPILOT_LLM_MODEL",
        ),
        description="Default model name used by the Agent runtime.",
    )
    llm_timeout_sec: int = Field(default=120, ge=5, le=600)

    # ASR configuration
    asr_provider: Literal["minimax", "openai", "local_whisper"] = Field(
        default="minimax",
        validation_alias=AliasChoices(
            "ASR_PROVIDER",
            "PODCAST_COPILOT_ASR_PROVIDER",
        ),
        description="ASR backend provider.",
    )
    asr_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "ASR_API_KEY",
            "MINIMAX_API_KEY",
            "PODCAST_COPILOT_ASR_API_KEY",
        ),
        description="API key for cloud ASR (falls back to OPENAI_API_KEY or LLM API key).",
    )
    asr_base_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "ASR_BASE_URL",
            "PODCAST_COPILOT_ASR_BASE_URL",
        ),
        description="Base URL for cloud ASR.",
    )
    asr_model: str = Field(
        default="asr-1.0",
        validation_alias=AliasChoices(
            "ASR_MODEL",
            "PODCAST_COPILOT_ASR_MODEL",
        ),
        description="Model name for cloud or local Whisper transcription.",
    )

    # Paths
    workspace_root: Path = Field(
        default=Path("workspace"),
        description="Root directory for isolated per-episode run workspaces.",
    )
    profiles_dir: Path = Field(
        default=Path("profiles"),
        description="Directory storing user podcast profile YAML files.",
    )
    templates_dir: Path = Field(
        default=Path("templates"),
        description="Directory storing built-in podcast profile templates.",
    )

    # Execution guardrails
    bash_timeout_sec: int = Field(default=120, ge=5, le=1800)
    max_agent_steps: int = Field(default=20, ge=1, le=100)
    max_tool_retries: int = Field(
        default=3,
        ge=0,
        le=20,
        validation_alias=AliasChoices(
            "MAX_TOOL_RETRIES",
            "PODCAST_COPILOT_MAX_TOOL_RETRIES",
        ),
        description="Maximum number of retries allowed per failing tool before raising an error.",
    )
    context_max_tokens: int = Field(
        default=64000,
        ge=500,
        le=2000000,
        validation_alias=AliasChoices(
            "LLM_MAX_CONTEXT_TOKENS",
            "PODCAST_COPILOT_CONTEXT_MAX_TOKENS",
        ),
        description="Context token budget above which automatic conversation compaction triggers.",
    )
    compact_threshold_ratio: float = Field(
        default=0.75,
        gt=0.1,
        le=0.95,
        description="Fraction of context_max_tokens that triggers proactive compaction.",
    )
    compact_keep_recent_messages: int = Field(
        default=6,
        ge=2,
        le=40,
        description="Number of most recent turn messages kept intact during compaction.",
    )
    ffmpeg_bin: str = Field(default="ffmpeg")
    ffprobe_bin: str = Field(default="ffprobe")

    @property
    def resolved_llm_api_key(self) -> str | None:
        """Return resolved LLM API key (empty strings normalized to None)."""
        key = (self.llm_api_key or "").strip()
        return key or None

    @property
    def resolved_llm_base_url(self) -> str:
        """Return normalized LLM base URL."""
        return (self.llm_base_url or DEFAULT_LLM_BASE_URL).strip().rstrip("/")

    @property
    def resolved_asr_api_key(self) -> str | None:
        """Return ASR key, falling back to OPENAI_API_KEY then LLM API key."""
        explicit = (self.asr_api_key or "").strip()
        if explicit:
            return explicit
        openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()
        if openai_key:
            return openai_key
        return self.resolved_llm_api_key

    @property
    def resolved_asr_base_url(self) -> str:
        """Return ASR base URL matching the configured ASR provider."""
        explicit = (self.asr_base_url or "").strip()
        if explicit:
            return explicit.rstrip("/")
        if self.asr_provider == "minimax":
            return DEFAULT_MINIMAX_BASE_URL
        openai_base = (os.getenv("OPENAI_BASE_URL") or "").strip()
        if openai_base:
            return openai_base.rstrip("/")
        if (self.asr_api_key or "").strip():
            return DEFAULT_OPENAI_BASE_URL
        return self.resolved_llm_base_url

    def resolved_workspace_root(self, base_dir: Path | None = None) -> Path:
        """Resolve workspace_root as an absolute path."""
        return _resolve_path(self.workspace_root, base_dir)

    def resolved_profiles_dir(self, base_dir: Path | None = None) -> Path:
        """Resolve profiles_dir as an absolute path."""
        return _resolve_path(self.profiles_dir, base_dir)

    def resolved_templates_dir(self, base_dir: Path | None = None) -> Path:
        """Resolve templates_dir as an absolute path."""
        return _resolve_path(self.templates_dir, base_dir)


def _resolve_path(path: Path, base_dir: Path | None) -> Path:
    if path.is_absolute():
        return path
    root = base_dir if base_dir is not None else Path.cwd()
    return (root / path).resolve()


def get_settings(**overrides: object) -> Settings:
    """Create a Settings instance with optional keyword overrides."""
    return Settings(**overrides)
