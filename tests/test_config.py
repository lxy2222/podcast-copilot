"""Unit tests for configuration loading and resolution."""

from __future__ import annotations

from pathlib import Path

from podcast_copilot.config import (
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    Settings,
    get_settings,
)

_CLEAR_ENV_KEYS = (
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "ASR_PROVIDER",
    "ASR_API_KEY",
    "MINIMAX_API_KEY",
    "ASR_BASE_URL",
    "ASR_MODEL",
    "PODCAST_COPILOT_LLM_API_KEY",
    "PODCAST_COPILOT_LLM_BASE_URL",
    "PODCAST_COPILOT_LLM_MODEL",
    "PODCAST_COPILOT_ASR_API_KEY",
    "PODCAST_COPILOT_ASR_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
)


def _clear_env(monkeypatch) -> None:
    for key in _CLEAR_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


def test_default_settings_use_deepseek_and_resolve_paths(tmp_path: Path, monkeypatch) -> None:
    _clear_env(monkeypatch)

    settings = Settings(_env_file=None)
    assert settings.llm_base_url == DEFAULT_LLM_BASE_URL
    assert settings.llm_model == DEFAULT_LLM_MODEL
    assert settings.resolved_llm_api_key is None
    assert settings.asr_provider == "minimax"
    assert settings.asr_model == "asr-1.0"
    assert settings.resolved_asr_base_url == "https://api.minimax.cn"
    assert settings.bash_timeout_sec == 120
    assert settings.resolved_workspace_root(tmp_path) == (tmp_path / "workspace").resolve()
    assert settings.resolved_profiles_dir(tmp_path) == (tmp_path / "profiles").resolve()


def test_dotenv_file_loads_concise_llm_and_asr_keys(tmp_path: Path, monkeypatch) -> None:
    _clear_env(monkeypatch)
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        (
            "LLM_API_KEY=sk-deepseek-test\n"
            "LLM_BASE_URL=https://api.deepseek.com/\n"
            "LLM_MODEL=deepseek-reasoner\n"
            "ASR_PROVIDER=local_whisper\n"
            "ASR_MODEL=medium\n"
        ),
        encoding="utf-8",
    )

    settings = Settings(_env_file=dotenv)
    assert settings.resolved_llm_api_key == "sk-deepseek-test"
    assert settings.resolved_llm_base_url == "https://api.deepseek.com"
    assert settings.llm_model == "deepseek-reasoner"
    assert settings.asr_provider == "local_whisper"
    assert settings.asr_model == "medium"


def test_prefixed_and_openai_fallbacks(monkeypatch) -> None:
    _clear_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-fallback")
    monkeypatch.setenv("PODCAST_COPILOT_LLM_MODEL", "gpt-4.1")
    monkeypatch.setenv("PODCAST_COPILOT_BASH_TIMEOUT_SEC", "45")

    settings = Settings(_env_file=None)
    assert settings.llm_model == "gpt-4.1"
    assert settings.bash_timeout_sec == 45
    assert settings.resolved_llm_api_key == "sk-openai-fallback"
    assert settings.resolved_asr_api_key == "sk-openai-fallback"


def test_explicit_overrides(monkeypatch) -> None:
    _clear_env(monkeypatch)
    settings = get_settings(
        _env_file=None,
        llm_api_key="sk-llm",
        asr_provider="openai",
        asr_api_key="sk-asr",
        llm_base_url="https://api.deepseek.com",
    )
    assert settings.resolved_llm_api_key == "sk-llm"
    assert settings.resolved_asr_api_key == "sk-asr"
    # When asr_api_key is provided separately without asr_base_url, default to OpenAI Whisper endpoint
    assert settings.resolved_asr_base_url == "https://api.openai.com/v1"
