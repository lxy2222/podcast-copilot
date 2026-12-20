"""Pluggable LLM client abstraction supporting OpenAI-compatible Tool Calling and JSON mode."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, Field

from podcast_copilot.config import Settings

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


class LLMToolCall(BaseModel):
    """Normalized tool call returned by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(BaseModel):
    """Normalized response from a single LLM turn."""

    content: str | None = None
    tool_calls: list[LLMToolCall] = Field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, int] = Field(default_factory=dict)


class BaseLLMClient(ABC):
    """Abstract interface for interchangeable LLM providers."""

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        """Run one chat completion turn with optional tool definitions."""

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.1,
    ) -> Any:
        """Request a structured JSON response and parse it safely."""
        resp = self.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            tools=None,
            temperature=temperature,
        )
        return parse_json_from_text(resp.content or "")


def parse_json_from_text(text: str) -> Any:
    """Extract and parse JSON from raw LLM text or fenced code blocks."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("LLM returned empty content when JSON was expected.")

    match = _JSON_FENCE_RE.search(cleaned)
    if match:
        cleaned = match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            start = cleaned.find(open_ch)
            end = cleaned.rfind(close_ch)
            if start != -1 and end > start:
                try:
                    return json.loads(cleaned[start : end + 1])
                except json.JSONDecodeError:
                    continue
        raise


class OpenAICompatibleLLMClient(BaseLLMClient):
    """OpenAI-compatible chat client (works with DeepSeek, OpenAI, Kimi, GLM, MiniMax, etc.)."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        timeout_sec: int = 120,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=float(timeout_sec),
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> OpenAICompatibleLLMClient:
        api_key = settings.resolved_llm_api_key
        if not api_key:
            raise RuntimeError(
                "LLM API key is not configured. Set LLM_API_KEY in your .env file."
            )
        return cls(
            api_key=api_key,
            base_url=settings.resolved_llm_base_url,
            model=settings.llm_model,
            timeout_sec=settings.llm_timeout_sec,
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        completion = self._client.chat.completions.create(**kwargs)
        choice = completion.choices[0]
        msg = choice.message

        parsed_calls: list[LLMToolCall] = []
        for tc in msg.tool_calls or []:
            raw_args = tc.function.arguments or "{}"
            try:
                args_dict = json.loads(raw_args)
                if not isinstance(args_dict, dict):
                    args_dict = {"value": args_dict}
            except json.JSONDecodeError:
                args_dict = {"_raw_arguments": raw_args}
            parsed_calls.append(
                LLMToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=args_dict,
                )
            )

        usage: dict[str, int] = {}
        if completion.usage is not None:
            usage = {
                "prompt_tokens": int(completion.usage.prompt_tokens or 0),
                "completion_tokens": int(completion.usage.completion_tokens or 0),
                "total_tokens": int(completion.usage.total_tokens or 0),
            }

        return LLMResponse(
            content=msg.content,
            tool_calls=parsed_calls,
            finish_reason=choice.finish_reason,
            usage=usage,
        )
