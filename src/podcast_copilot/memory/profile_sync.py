"""RSS Feed and podcast webpage ingestion for initializing/updating Podcast Profiles."""

from __future__ import annotations

import json
import logging
import re
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin

import httpx
from pydantic import BaseModel, Field

from podcast_copilot.agent.llm import BaseLLMClient
from podcast_copilot.memory.profile import (
    DurationRange,
    PodcastProfile,
    ProfileSource,
    StylePreferences,
    get_nested_value,
    set_nested_value,
    slugify_profile_id,
)

_ITUNES_NS = "http://www.itunes.com/dtds/podcast-1.0.dtd"
_TAG_STRIP_RE = re.compile(r"<[^>]+>")


class EpisodeMeta(BaseModel):
    """Lightweight metadata for one published episode parsed from RSS/webpage."""

    title: str
    description: str = ""
    duration_min: int | None = None


class ParsedShowMetadata(BaseModel):
    """Structured metadata extracted from an RSS feed or podcast webpage."""

    title: str
    description: str = ""
    author: str = ""
    language: str = "zh-CN"
    categories: list[str] = Field(default_factory=list)
    rss_url: str = ""
    web_url: str = ""
    episodes: list[EpisodeMeta] = Field(default_factory=list)


def _clean_html_text(raw: str, max_len: int = 400) -> str:
    text = _TAG_STRIP_RE.sub(" ", raw or "")
    text = " ".join(text.split())
    return text[:max_len]


def _parse_itunes_duration_min(raw: str | None) -> int | None:
    if not raw:
        return None
    s = raw.strip()
    if s.isdigit():
        return max(1, round(int(s) / 60))
    parts = s.split(":")
    if all(p.isdigit() for p in parts):
        nums = [int(p) for p in parts]
        if len(nums) == 3:
            total_sec = nums[0] * 3600 + nums[1] * 60 + nums[2]
        elif len(nums) == 2:
            total_sec = nums[0] * 60 + nums[1]
        else:
            return None
        return max(1, round(total_sec / 60))
    return None


def parse_rss_xml(xml_text: str, *, rss_url: str = "", max_episodes: int = 10) -> ParsedShowMetadata:
    """Parse standard podcast RSS XML (with optional iTunes tags)."""
    root = ET.fromstring(xml_text)
    channel = root.find("channel")
    if channel is None:
        raise ValueError("RSS feed does not contain a <channel> element.")

    def _text(parent: ET.Element, tag: str) -> str:
        el = parent.find(tag)
        return (el.text or "").strip() if el is not None and el.text else ""

    title = _text(channel, "title") or "Untitled Podcast"
    description = _clean_html_text(
        _text(channel, "description") or _text(channel, f"{{{_ITUNES_NS}}}summary"),
        max_len=800,
    )
    author = _text(channel, f"{{{_ITUNES_NS}}}author") or _text(channel, "managingEditor")
    language = _text(channel, "language") or "zh-CN"
    link = _text(channel, "link")

    categories: list[str] = []
    for cat in channel.findall(f"{{{_ITUNES_NS}}}category"):
        txt = (cat.attrib.get("text") or "").strip()
        if txt:
            categories.append(txt)

    episodes: list[EpisodeMeta] = []
    for item in channel.findall("item")[:max_episodes]:
        ep_title = _text(item, "title")
        if not ep_title:
            continue
        ep_desc = _clean_html_text(
            _text(item, "description") or _text(item, f"{{{_ITUNES_NS}}}summary"),
            max_len=240,
        )
        ep_dur = _parse_itunes_duration_min(_text(item, f"{{{_ITUNES_NS}}}duration"))
        episodes.append(EpisodeMeta(title=ep_title, description=ep_desc, duration_min=ep_dur))

    return ParsedShowMetadata(
        title=title,
        description=description,
        author=author,
        language=language,
        categories=categories,
        rss_url=rss_url,
        web_url=link,
        episodes=episodes,
    )


class _SimplePodcastHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.title_chunks: list[str] = []
        self._in_title = False
        self._in_ld_json = False
        self._ld_chunks: list[str] = []
        self.ld_json_blocks: list[str] = []
        self.meta: dict[str, str] = {}
        self.rss_links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        t = tag.lower()
        if t == "title":
            self._in_title = True
        elif t == "script" and attr_map.get("type", "").lower() == "application/ld+json":
            self._in_ld_json = True
            self._ld_chunks = []
        elif t == "meta":
            key = (attr_map.get("property") or attr_map.get("name") or "").lower()
            content = attr_map.get("content", "").strip()
            if key and content:
                self.meta[key] = content
        elif t == "link":
            rel = attr_map.get("rel", "").lower()
            typ = attr_map.get("type", "").lower()
            href = attr_map.get("href", "").strip()
            if href and "alternate" in rel and ("rss" in typ or "atom" in typ or "xml" in typ):
                self.rss_links.append(href)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
        elif t == "script" and self._in_ld_json:
            self._in_ld_json = False
            block = "".join(self._ld_chunks).strip()
            if block:
                self.ld_json_blocks.append(block)

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_chunks.append(data)
        elif self._in_ld_json:
            self._ld_chunks.append(data)


def parse_podcast_html(html_text: str, *, web_url: str = "") -> tuple[ParsedShowMetadata, str | None]:
    """Extract podcast metadata and any discovered RSS feed link from an HTML webpage."""
    parser = _SimplePodcastHTMLParser()
    parser.feed(html_text)

    discovered_rss = urljoin(web_url, parser.rss_links[0]) if parser.rss_links else None
    title = (
        parser.meta.get("og:title")
        or "".join(parser.title_chunks).strip()
        or "Untitled Podcast"
    )
    description = (
        parser.meta.get("og:description")
        or parser.meta.get("description")
        or ""
    )
    author = parser.meta.get("author") or ""
    episodes: list[EpisodeMeta] = []

    for raw_block in parser.ld_json_blocks:
        try:
            obj = json.loads(raw_block)
        except json.JSONDecodeError:
            continue
        candidates = obj if isinstance(obj, list) else [obj]
        for entry in candidates:
            if not isinstance(entry, dict):
                continue
            if entry.get("name") and title == "Untitled Podcast":
                title = str(entry["name"])
            if entry.get("description") and not description:
                description = _clean_html_text(str(entry["description"]), max_len=800)
            if isinstance(entry.get("author"), dict) and entry["author"].get("name") and not author:
                author = str(entry["author"]["name"])
            for ep in entry.get("episode", []) or []:
                if isinstance(ep, dict) and ep.get("name"):
                    episodes.append(
                        EpisodeMeta(
                            title=str(ep["name"]),
                            description=_clean_html_text(str(ep.get("description") or ""), max_len=240),
                        )
                    )

    meta = ParsedShowMetadata(
        title=title.strip(),
        description=_clean_html_text(description, max_len=800),
        author=author.strip(),
        web_url=web_url,
        rss_url=discovered_rss or "",
        episodes=episodes[:10],
    )
    return meta, discovered_rss


def fetch_show_metadata(url: str, *, timeout_sec: float = 20.0) -> ParsedShowMetadata:
    """Fetch and parse podcast metadata from an RSS feed URL or podcast webpage URL."""
    headers = {
        "User-Agent": "PodcastCopilot/0.1 (+https://github.com/podcast-copilot)",
        "Accept": "application/rss+xml, application/xml, text/xml, text/html;q=0.9, */*;q=0.8",
    }
    with httpx.Client(timeout=timeout_sec, follow_redirects=True, headers=headers) as client:
        resp = client.get(url)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "").lower()
        body = resp.text
        final_url = str(resp.url)

        looks_like_xml = (
            "xml" in content_type
            or body.lstrip().startswith("<?xml")
            or "<rss" in body[:500].lower()
        )
        if looks_like_xml:
            return parse_rss_xml(body, rss_url=final_url)

        html_meta, discovered_rss = parse_podcast_html(body, web_url=final_url)
        if discovered_rss:
            try:
                rss_resp = client.get(discovered_rss)
                rss_resp.raise_for_status()
                rss_meta = parse_rss_xml(rss_resp.text, rss_url=str(rss_resp.url))
                if not rss_meta.web_url:
                    rss_meta.web_url = final_url
                return rss_meta
            except Exception:  # noqa: BLE001
                return html_meta
        return html_meta


def _heuristic_draft_profile(meta: ParsedShowMetadata, *, profile_id: str | None = None) -> PodcastProfile:
    durations = [ep.duration_min for ep in meta.episodes if ep.duration_min]
    if durations:
        d_min = max(10, min(durations) - 5)
        d_max = max(d_min + 10, max(durations) + 5)
    else:
        d_min, d_max = 30, 60

    hosts = [h.strip() for h in re.split(r"[,、/&＆]+", meta.author) if h.strip()]
    fmt = "solo" if len(hosts) == 1 else "casual_conversation"

    return PodcastProfile(
        id=profile_id or slugify_profile_id(meta.title),
        name=meta.title,
        language=meta.language or "zh-CN",
        format=fmt,
        description=meta.description,
        source=ProfileSource(
            web_url=meta.web_url,
            rss_url=meta.rss_url,
            last_synced_at=datetime.now(UTC).isoformat(),
        ),
        hosts=hosts,
        target_duration_min=DurationRange(min=d_min, max=d_max),
        style=StylePreferences(
            tone="自然、流畅、贴合节目原有风格",
            editing_level="moderate",
            preserve=["自然笑声与真实情绪", "核心观点与精彩案例"],
            reduce=["重复表达", "过长口头禅与停顿"],
            remove=["设备试音", "明确口误重录"],
        ),
        recent_episodes_summary=[
            f"{ep.title}" + (f"（约{ep.duration_min}分钟）" if ep.duration_min else "")
            for ep in meta.episodes[:6]
        ],
    )


def synthesize_profile_from_metadata(
    meta: ParsedShowMetadata,
    *,
    llm_client: BaseLLMClient | None = None,
    existing: PodcastProfile | None = None,
    profile_id: str | None = None,
) -> tuple[PodcastProfile, list[str]]:
    """Build or safely merge a PodcastProfile from RSS/webpage metadata.

    Locked fields in `existing.locked_fields` are never overwritten silently.
    Returns `(updated_profile, change_notes)`.
    """
    draft = _heuristic_draft_profile(meta, profile_id=profile_id or (existing.id if existing else None))

    if llm_client is not None:
        system_prompt = (
            "你是一位播客制作顾问。请根据抓取到的播客节目简介与近期单集列表，"
            "推断该节目的剪辑风格档案，返回严格 JSON：\n"
            "{\n"
            '  "format": "casual_conversation | interview | solo | roundtable",\n'
            '  "hosts": ["主播名"],\n'
            '  "tone": "简短风格描述",\n'
            '  "editing_level": "light | moderate | tight",\n'
            '  "preserve": ["建议保留项1", "建议保留项2"],\n'
            '  "reduce": ["建议精简项1"],\n'
            '  "remove": ["建议删除项1"]\n'
            "}"
        )
        ep_lines = "\n".join(
            f"- {ep.title} ({ep.duration_min or '?'} min): {ep.description}"
            for ep in meta.episodes[:8]
        )
        user_prompt = (
            f"节目名称：{meta.title}\n"
            f"作者/主播字段：{meta.author}\n"
            f"分类：{', '.join(meta.categories)}\n"
            f"简介：{meta.description}\n"
            f"近期单集：\n{ep_lines or '无'}"
        )
        try:
            inferred: dict[str, Any] = llm_client.complete_json(system_prompt, user_prompt, temperature=0.2)
            if isinstance(inferred, dict):
                if inferred.get("format"):
                    draft.format = str(inferred["format"])
                if isinstance(inferred.get("hosts"), list) and inferred["hosts"]:
                    draft.hosts = [str(h) for h in inferred["hosts"]]
                if inferred.get("tone"):
                    draft.style.tone = str(inferred["tone"])
                if inferred.get("editing_level") in {"light", "moderate", "tight"}:
                    draft.style.editing_level = inferred["editing_level"]
                for key in ("preserve", "reduce", "remove"):
                    vals = inferred.get(key)
                    if isinstance(vals, list) and vals:
                        setattr(draft.style, key, [str(v) for v in vals])
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).warning(
                "LLM profile synthesis failed, using heuristic draft: %s", exc
            )

    if existing is None:
        return draft, [f"Initialized new profile '{draft.id}' from {meta.rss_url or meta.web_url}."]

    # Non-destructive merge respecting locked_fields
    merged_dict = existing.model_dump(mode="json")
    draft_dict = draft.model_dump(mode="json")
    locked = set(existing.locked_fields)
    notes: list[str] = []

    updatable_paths = [
        "name",
        "description",
        "language",
        "format",
        "hosts",
        "source",
        "target_duration_min",
        "recent_episodes_summary",
        "style.tone",
        "style.editing_level",
        "style.preserve",
        "style.reduce",
        "style.remove",
    ]
    for path in updatable_paths:
        old_val = get_nested_value(merged_dict, path)
        new_val = get_nested_value(draft_dict, path)
        if old_val == new_val:
            continue
        if path in locked:
            notes.append(f"Skipped locked field '{path}' (kept user-confirmed value).")
            continue
        set_nested_value(merged_dict, path, new_val)
        notes.append(f"Updated '{path}'.")

    merged = PodcastProfile.model_validate(merged_dict)
    return merged, notes or ["No changes detected."]
