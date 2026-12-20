"""Unit tests for Podcast Profile storage and RSS/webpage synchronization."""

from __future__ import annotations

from pathlib import Path

from podcast_copilot.memory.profile import ProfileStore
from podcast_copilot.memory.profile_sync import (
    parse_podcast_html,
    parse_rss_xml,
    synthesize_profile_from_metadata,
)

_SAMPLE_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title>日常重启</title>
    <link>https://example.com/richang</link>
    <language>zh-CN</language>
    <description><![CDATA[<p>两位朋友聊聊工作、AI 与生活重启的播客。</p>]]></description>
    <itunes:author>小宇、储储</itunes:author>
    <itunes:category text="Society &amp; Culture" />
    <item>
      <title>EP03 抠抠搜搜花了很多小钱</title>
      <description>聊聊消费观和日常开销</description>
      <itunes:duration>00:52:10</itunes:duration>
    </item>
    <item>
      <title>EP04 AI 裁员下半场</title>
      <description>聊聊职场变化与焦虑</description>
      <itunes:duration>00:48:30</itunes:duration>
    </item>
  </channel>
</rss>
"""

_SAMPLE_HTML = """<!doctype html>
<html>
  <head>
    <title>下班以后 - 播客主页</title>
    <meta property="og:title" content="下班以后" />
    <meta property="og:description" content="两个职场人下班后的轻松吐槽节目。" />
    <link rel="alternate" type="application/rss+xml" href="/feed.xml" />
  </head>
  <body><h1>下班以后</h1></body>
</html>
"""


def test_parse_rss_and_html_metadata() -> None:
    meta = parse_rss_xml(_SAMPLE_RSS, rss_url="https://example.com/rss.xml")
    assert meta.title == "日常重启"
    assert meta.author == "小宇、储储"
    assert len(meta.episodes) == 2
    assert meta.episodes[0].duration_min == 52
    assert meta.episodes[1].duration_min == 48

    html_meta, discovered_rss = parse_podcast_html(_SAMPLE_HTML, web_url="https://example.com/show")
    assert html_meta.title == "下班以后"
    assert "职场人" in html_meta.description
    assert discovered_rss == "https://example.com/feed.xml"


def test_profile_store_and_non_destructive_sync_respects_locked_fields(tmp_path: Path) -> None:
    templates_dir = Path(__file__).resolve().parent.parent / "templates"
    store = ProfileStore(profiles_dir=tmp_path / "profiles", templates_dir=templates_dir)

    avail = store.list_available()
    assert "richang_chongqi" in avail["templates"]

    existing = store.load("richang_chongqi")
    original_preserve = list(existing.style.preserve)
    original_remove = list(existing.style.remove)

    meta = parse_rss_xml(_SAMPLE_RSS, rss_url="https://example.com/rss.xml")
    updated, notes = synthesize_profile_from_metadata(meta, existing=existing)

    # Unlocked metadata updated cleanly
    assert updated.source.rss_url == "https://example.com/rss.xml"
    assert len(updated.recent_episodes_summary) == 2
    assert "EP04 AI 裁员下半场" in updated.recent_episodes_summary[1]

    # Locked human preferences strictly preserved
    assert updated.style.preserve == original_preserve
    assert updated.style.remove == original_remove
    assert any("Skipped locked field 'style.preserve'" in n for n in notes)

    saved_path = store.save(updated)
    assert saved_path.is_file()
    reloaded = store.load("richang_chongqi")
    assert reloaded.source.rss_url == "https://example.com/rss.xml"
