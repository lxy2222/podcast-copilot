"""Context token estimation and two-stage conversation compaction for long Agent runs."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal

from pydantic import BaseModel

from podcast_copilot.agent.llm import BaseLLMClient

logger = logging.getLogger(__name__)

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
_OVERFLOW_MARKERS = (
    "context_length_exceeded",
    "maximum context length",
    "context window",
    "too many tokens",
    "prompt is too long",
    "input length",
)


class CompactionRecord(BaseModel):
    """Audit record describing one context compaction pass."""

    trigger: Literal["threshold", "overflow_retry"]
    strategy: Literal["tool_prune", "llm_summary", "fallback_summary"]
    before_tokens: int
    after_tokens: int
    messages_before: int
    messages_after: int


def is_context_overflow_error(exc: Exception) -> bool:
    """Return True if an LLM SDK exception indicates context/token limit overflow."""
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in _OVERFLOW_MARKERS)


def estimate_text_tokens(text: str) -> int:
    """Conservative, dependency-free token estimator supporting Chinese and English/JSON."""
    if not text:
        return 0
    cjk_count = len(_CJK_RE.findall(text))
    other_count = len(text) - cjk_count
    # Conservative estimate: ~1 token per CJK char, ~1 token per 3.5 non-CJK chars
    return max(1, round(cjk_count * 1.0 + other_count / 3.5))


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate total prompt tokens across OpenAI-format chat messages."""
    total = 0
    for msg in messages:
        total += 6  # per-message framing overhead
        content = msg.get("content")
        if isinstance(content, str):
            total += estimate_text_tokens(content)
        elif content is not None:
            total += estimate_text_tokens(json.dumps(content, ensure_ascii=False))
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            total += estimate_text_tokens(json.dumps(tool_calls, ensure_ascii=False))
    return total


def _find_safe_tail_start(messages: list[dict[str, Any]], *, keep_recent: int) -> int:
    """Choose a split index >= 2 that never separates an assistant(tool_calls) from its tool replies."""
    n = len(messages)
    if n <= 2:
        return n
    cut = max(2, n - max(1, keep_recent))
    # Never start the kept tail on a `role == "tool"` message; walk backward to its assistant turn
    while cut > 2 and messages[cut].get("role") == "tool":
        cut -= 1
    return cut


def _prune_old_tool_messages(
    messages: list[dict[str, Any]],
    *,
    tail_start: int,
    max_field_chars: int = 300,
) -> list[dict[str, Any]]:
    """Stage 1: Compact verbose tool payloads in older turns while keeping summaries and artifact paths."""
    pruned: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        if idx >= tail_start or msg.get("role") != "tool":
            pruned.append(msg)
            continue

        raw_content = msg.get("content")
        if not isinstance(raw_content, str) or len(raw_content) <= max_field_chars:
            pruned.append(msg)
            continue

        new_content = raw_content
        try:
            parsed = json.loads(raw_content)
            if isinstance(parsed, dict):
                compact_obj: dict[str, Any] = {
                    k: parsed[k]
                    for k in ("ok", "summary", "artifacts", "error")
                    if k in parsed and parsed[k] is not None
                }
                if "data" in parsed and isinstance(parsed["data"], dict):
                    # Preserve lightweight scalar metrics only
                    slim_data = {
                        dk: dv
                        for dk, dv in parsed["data"].items()
                        if isinstance(dv, (bool, int, float))
                        or (isinstance(dv, str) and len(dv) <= 120)
                    }
                    if slim_data:
                        compact_obj["data"] = slim_data
                compact_obj["_pruned"] = True
                new_content = json.dumps(compact_obj, ensure_ascii=False)
        except json.JSONDecodeError:
            new_content = raw_content[:max_field_chars] + "... [compacted]"

        updated = dict(msg)
        updated["content"] = new_content
        pruned.append(updated)
    return pruned


def _render_messages_for_summary(middle: list[dict[str, Any]], max_chars: int = 12000) -> str:
    lines: list[str] = []
    for msg in middle:
        role = msg.get("role", "unknown")
        if role == "assistant" and msg.get("tool_calls"):
            calls = [
                f"{tc.get('function', {}).get('name', '?')}({tc.get('function', {}).get('arguments', '')[:160]})"
                for tc in msg["tool_calls"]
            ]
            lines.append(f"ASSISTANT_CALLS: {', '.join(calls)}")
        else:
            content = str(msg.get("content") or "").strip()
            lines.append(f"{role.upper()}: {content[:600]}")
    joined = "\n".join(lines)
    if len(joined) > max_chars:
        return joined[:max_chars] + "\n...[truncated older history]"
    return joined


def _fallback_summary_text(middle: list[dict[str, Any]]) -> str:
    """Deterministic zero-LLM summary used when summarizer LLM call fails or overflows."""
    bullets: list[str] = []
    for msg in middle:
        role = msg.get("role")
        if role == "tool":
            raw = str(msg.get("content") or "")
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict) and obj.get("summary"):
                    art = obj.get("artifacts")
                    art_str = f" | artifacts={art}" if art else ""
                    bullets.append(f"- Tool result (ok={obj.get('ok')}): {obj['summary']}{art_str}")
                    continue
            except json.JSONDecodeError:
                pass
            bullets.append(f"- Tool output: {raw[:180]}")
        elif role == "assistant" and msg.get("content"):
            bullets.append(f"- Assistant note: {str(msg['content'])[:180]}")
    body = "\n".join(bullets[-12:]) if bullets else "- Completed earlier tool steps."
    return (
        "[历史上下文已自动压缩 - 工作记忆检查点]\n"
        "以下为早前步骤的关键结论与已生成产物，请基于此继续完成剩余步骤，不要重复执行已完成工具：\n"
        f"{body}"
    )


def _llm_summarize_middle(
    middle: list[dict[str, Any]],
    *,
    llm_client: BaseLLMClient,
) -> tuple[str, Literal["llm_summary", "fallback_summary"]]:
    transcript = _render_messages_for_summary(middle)
    system_prompt = (
        "你是上下文压缩器。请将以下播客剪辑 Agent 的早期执行记录压缩为简洁、高保真的中文工作记忆摘要。"
        "必须保留：1) 已完成哪些工具及结果（单/多轨判定、偏移秒数与置信度、降噪路径、转写段数等）；"
        "2) 所有已生成产物的精确路径；3) 遇到的告警或错误；4) 尚未完成的待办步骤。"
        "严禁编造数据，总长度控制在 400 字以内。"
    )
    try:
        resp = llm_client.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": transcript},
            ],
            tools=None,
            temperature=0.0,
        )
        summary = (resp.content or "").strip()
        if summary:
            return (
                "[历史上下文已自动压缩 - 工作记忆检查点]\n"
                "请基于以下已完成进度继续执行剩余工具，不要重复调用已成功完成的步骤：\n"
                f"{summary}"
            ), "llm_summary"
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM context summarization failed, using deterministic fallback: %s", exc)

    return _fallback_summary_text(middle), "fallback_summary"


def compact_messages(
    messages: list[dict[str, Any]],
    *,
    target_tokens: int,
    keep_recent_messages: int,
    llm_client: BaseLLMClient,
    trigger: Literal["threshold", "overflow_retry"] = "threshold",
    force_summarize: bool = False,
) -> tuple[list[dict[str, Any]], CompactionRecord | None]:
    """Compress chat history while preserving [system, initial_user] and recent valid tool turns."""
    before_tokens = estimate_messages_tokens(messages)
    messages_before = len(messages)
    if messages_before <= 3:
        return messages, None

    tail_start = _find_safe_tail_start(messages, keep_recent=keep_recent_messages)

    # Stage 1: Cheap lossless-ish pruning of bulky older tool outputs
    stage1 = _prune_old_tool_messages(messages, tail_start=tail_start)
    stage1_tokens = estimate_messages_tokens(stage1)

    if not force_summarize and stage1_tokens <= target_tokens and stage1_tokens < before_tokens:
        return stage1, CompactionRecord(
            trigger=trigger,
            strategy="tool_prune",
            before_tokens=before_tokens,
            after_tokens=stage1_tokens,
            messages_before=messages_before,
            messages_after=len(stage1),
        )

    # Stage 2: Collapse middle turns [2 : tail_start] into one structured checkpoint message
    # If tail_start == 2 (e.g. very few messages with huge payloads), shrink keep_recent to 2
    if tail_start <= 2 and len(stage1) > 4:
        tail_start = _find_safe_tail_start(stage1, keep_recent=2)

    middle = stage1[2:tail_start]
    if not middle:
        if stage1_tokens < before_tokens:
            return stage1, CompactionRecord(
                trigger=trigger,
                strategy="tool_prune",
                before_tokens=before_tokens,
                after_tokens=stage1_tokens,
                messages_before=messages_before,
                messages_after=len(stage1),
            )
        return messages, None

    checkpoint_text, strategy = _llm_summarize_middle(middle, llm_client=llm_client)
    compacted = [
        stage1[0],  # system prompt
        stage1[1],  # original user instruction
        {"role": "user", "content": checkpoint_text},
        *stage1[tail_start:],
    ]
    after_tokens = estimate_messages_tokens(compacted)
    return compacted, CompactionRecord(
        trigger=trigger,
        strategy=strategy,
        before_tokens=before_tokens,
        after_tokens=after_tokens,
        messages_before=messages_before,
        messages_after=len(compacted),
    )
