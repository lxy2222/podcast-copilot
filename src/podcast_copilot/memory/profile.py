"""Podcast Profile schema, YAML storage, and locked-field protection."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class ProfileSource(BaseModel):
    """External RSS or podcast webpage links used to sync show metadata."""

    web_url: str = ""
    rss_url: str = ""
    last_synced_at: str = ""


class DurationRange(BaseModel):
    """Target episode length range in minutes."""

    min: int = Field(default=30, ge=1)
    max: int = Field(default=60, ge=1)


class StylePreferences(BaseModel):
    """Editorial taste and keep/reduce/remove rules for a show."""

    tone: str = "自然、真实、流畅"
    editing_level: Literal["light", "moderate", "tight"] = "moderate"
    preserve: list[str] = Field(default_factory=list)
    reduce: list[str] = Field(default_factory=list)
    remove: list[str] = Field(default_factory=list)


class AudioPreferences(BaseModel):
    """Default audio processing preferences for a show."""

    denoise: Literal["gentle", "standard", "strong"] = "gentle"
    balance_voices: bool = True


class PodcastProfile(BaseModel):
    """Persistent show-level configuration isolated per podcast."""

    id: str
    name: str
    language: str = "zh-CN"
    format: str = "casual_conversation"
    description: str = ""
    source: ProfileSource = Field(default_factory=ProfileSource)
    hosts: list[str] = Field(default_factory=list)
    target_duration_min: DurationRange = Field(default_factory=DurationRange)
    style: StylePreferences = Field(default_factory=StylePreferences)
    audio: AudioPreferences = Field(default_factory=AudioPreferences)
    recent_episodes_summary: list[str] = Field(default_factory=list)
    locked_fields: list[str] = Field(default_factory=lambda: ["style.preserve", "style.remove"])

    def to_prompt_summary(self) -> str:
        """Render profile into concise prompt guidance for the editing Agent."""
        hosts = "、".join(self.hosts) if self.hosts else "未指定"
        preserve = "；".join(self.style.preserve) if self.style.preserve else "无"
        reduce_items = "；".join(self.style.reduce) if self.style.reduce else "无"
        remove_items = "；".join(self.style.remove) if self.style.remove else "无"
        return (
            f"节目名：《{self.name}》（形式：{self.format}，语言：{self.language}，主播：{hosts}）\n"
            f"节目简介：{self.description or '无'}\n"
            f"目标时长：{self.target_duration_min.min}~{self.target_duration_min.max} 分钟，"
            f"基调：{self.style.tone}，剪辑强度：{self.style.editing_level}，"
            f"默认降噪：{self.audio.denoise}\n"
            f"必须保留：{preserve}\n"
            f"适度精简：{reduce_items}\n"
            f"明确删除：{remove_items}"
        )


def slugify_profile_id(name: str) -> str:
    """Create a filesystem-safe profile identifier."""
    cleaned = re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff]+", "_", name.strip()).strip("_")
    return cleaned.lower() or "custom_podcast"


def get_nested_value(data: dict[str, Any], dotted_key: str) -> Any:
    """Read a dotted path such as 'style.preserve' from a nested dict."""
    cur: Any = data
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def set_nested_value(data: dict[str, Any], dotted_key: str, value: Any) -> None:
    """Write a dotted path such as 'style.preserve' into a nested dict."""
    parts = dotted_key.split(".")
    cur = data
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


class ProfileStore:
    """Loads and saves PodcastProfile YAML files across user profiles and built-in templates."""

    def __init__(self, profiles_dir: Path, templates_dir: Path) -> None:
        self.profiles_dir = profiles_dir.resolve()
        self.templates_dir = templates_dir.resolve()

    def load(self, name_or_path: str) -> PodcastProfile:
        """Load a profile by direct YAML path, user profile ID, or built-in template ID."""
        candidate = Path(name_or_path).expanduser()
        if candidate.is_file():
            return self._load_yaml(candidate)

        for directory in (self.profiles_dir, self.templates_dir):
            for suffix in (".yaml", ".yml"):
                p = directory / f"{name_or_path}{suffix}"
                if p.is_file():
                    return self._load_yaml(p)

        raise FileNotFoundError(
            f"Podcast profile '{name_or_path}' not found in {self.profiles_dir} or {self.templates_dir}."
        )

    def save(self, profile: PodcastProfile) -> Path:
        """Save a PodcastProfile to profiles_dir/<id>.yaml."""
        self.profiles_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.profiles_dir / f"{profile.id}.yaml"
        payload = profile.model_dump(mode="json")
        out_path.write_text(
            yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return out_path

    def list_available(self) -> dict[str, list[str]]:
        """Return available user profiles and built-in templates."""
        def _scan(d: Path) -> list[str]:
            if not d.is_dir():
                return []
            return sorted(p.stem for p in d.iterdir() if p.suffix.lower() in {".yaml", ".yml"})

        return {
            "profiles": _scan(self.profiles_dir),
            "templates": _scan(self.templates_dir),
        }

    @staticmethod
    def _load_yaml(path: Path) -> PodcastProfile:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if "id" not in raw:
            raw["id"] = path.stem
        return PodcastProfile.model_validate(raw)
