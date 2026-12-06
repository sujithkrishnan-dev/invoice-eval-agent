"""Model access through the OpenAI SDK (works against Ollama or any OpenAI-compatible server).

Two small interfaces so the agent never depends on a vendor:
  ChatModel  - chat with tool calling (the agent's brain)
  Vision     - read an image and return text (used by the extract_fields tool)
"""
from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "qwen2.5:3b"


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ChatResult:
    content: str | None
    tool_calls: list[ToolCall]
    assistant_message: dict[str, Any]
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float = 0.0


@dataclass
class VisionResult:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float = 0.0


class ChatModel(Protocol):
    name: str

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResult: ...


class Vision(Protocol):
    name: str

    def read(self, png_bytes: bytes, prompt: str) -> VisionResult: ...


@dataclass
class Settings:
    base_url: str = DEFAULT_BASE_URL
    api_key: str = ""
    model: str = DEFAULT_MODEL
    extra: dict = field(default_factory=dict)


def load_settings() -> Settings:
    """Read .env (if present) then the environment."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:  # dotenv is optional at runtime
        pass
    return Settings(
        base_url=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL),
        api_key=os.environ.get("LLM_API_KEY", ""),
        model=os.environ.get("LLM_MODEL", DEFAULT_MODEL),
    )


OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_VISION_MODEL = "qwen2.5vl"


def load_vision_settings() -> Settings:
    """Vision defaults to local Ollama. Override with LLM_VISION_*."""
    load_settings()  # loads .env
    return Settings(
        base_url=os.environ.get("LLM_VISION_BASE_URL", OLLAMA_BASE_URL),
        api_key=os.environ.get("LLM_VISION_API_KEY", "ollama"),
        model=os.environ.get("LLM_VISION_MODEL", OLLAMA_VISION_MODEL),
    )


def _client(settings: Settings):
    from openai import OpenAI
    if not settings.api_key:
        raise RuntimeError("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")
    return OpenAI(base_url=settings.base_url, api_key=settings.api_key)


def _tokens(resp) -> tuple[int | None, int | None]:
    usage = getattr(resp, "usage", None)
    return (getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None))


class OpenAIChat:
    def __init__(self, settings: Settings | None = None):
        self._settings = settings or load_settings()
        self.name = self._settings.model
        self._client = _client(self._settings)

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResult:
        kwargs: dict[str, Any] = {"model": self._settings.model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
        start = time.perf_counter()
        resp = self._client.chat.completions.create(**kwargs)
        latency = time.perf_counter() - start
        msg = resp.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_unparsable_arguments": tc.function.arguments}
            calls.append(ToolCall(tc.id, tc.function.name, args))
        assistant: dict[str, Any] = {"role": "assistant", "content": msg.content}
        if msg.tool_calls:
            assistant["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ]
        p, c = _tokens(resp)
        return ChatResult(msg.content, calls, assistant, p, c, latency)


class OpenAIVision:
    def __init__(self, settings: Settings | None = None):
        self._settings = settings or load_vision_settings()
        self.name = self._settings.model
        self._client = _client(self._settings)

    def read(self, png_bytes: bytes, prompt: str) -> VisionResult:
        data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode()
        messages = [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]}]
        start = time.perf_counter()
        resp = self._client.chat.completions.create(model=self._settings.model, messages=messages)
        latency = time.perf_counter() - start
        p, c = _tokens(resp)
        return VisionResult(resp.choices[0].message.content or "", p, c, latency)
