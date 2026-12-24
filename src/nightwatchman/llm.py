"""Language/vision model backends.

Both backends do one thing: send a prompt, optional JPEG images and a JSON
schema, and return a dict that matches the schema. Everything else in the
project talks to the ``LLM`` protocol, so tests use a fake and never need a
model.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Sequence
from typing import Any, Protocol

import httpx


class LLMError(RuntimeError):
    """The model could not be reached or returned something unusable."""


class LLM(Protocol):
    model: str

    def ask(
        self, prompt: str, schema: dict[str, Any], images: Sequence[bytes] = ()
    ) -> dict[str, Any]: ...


def _parse(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError(f"Model did not return JSON: {text[:200]!r}") from exc
    if not isinstance(data, dict):
        raise LLMError(f"Model returned {type(data).__name__}, expected an object")
    return data


# Qwen3-style "thinking" models reason at length before answering and cannot be
# told not to. For a verifier that is seconds of latency per alarm, and on the
# small models that run on a laptop the reasoning often never terminates.
# Starting the assistant's turn with an empty think block skips that phase.
_EMPTY_THINK = "<think>\n\n</think>\n\n"


class OllamaLLM:
    """A local model served by Ollama. Nothing leaves the machine."""

    def __init__(
        self,
        model: str,
        host: str = "http://127.0.0.1:11434",
        timeout: float = 120.0,
        *,
        allow_thinking: bool = False,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.allow_thinking = allow_thinking
        self._client = client or httpx.Client(base_url=host.rstrip("/"), timeout=timeout)
        self._thinks: bool | None = None  # learnt from the server on first use

    def _is_thinking_model(self) -> bool:
        if self._thinks is None:
            try:
                shown = self._client.post("/api/show", json={"model": self.model}).json()
                self._thinks = "thinking" in shown.get("capabilities", [])
            except (httpx.HTTPError, ValueError):
                self._thinks = False
        return self._thinks

    def ask(
        self, prompt: str, schema: dict[str, Any], images: Sequence[bytes] = ()
    ) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            message["images"] = [base64.b64encode(img).decode("ascii") for img in images]
        messages = [message]
        if not self.allow_thinking and self._is_thinking_model():
            messages.append({"role": "assistant", "content": _EMPTY_THINK})
        body = {
            "model": self.model,
            "messages": messages,
            "format": schema,  # constrained decoding: output always fits the schema
            "stream": False,
            "keep_alive": "30m",
            # num_predict bounds a runaway generation; answers here are ~100 tokens.
            "options": {"temperature": 0, "seed": 7, "num_ctx": 8192, "num_predict": 800},
        }
        try:
            response = self._client.post("/api/chat", json=body)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise LLMError(f"Ollama {exc.response.status_code}: {exc.response.text[:200]}") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Cannot reach Ollama ({exc}). Is `ollama serve` running?") from exc
        return _parse(response.json()["message"]["content"])

    def available(self) -> bool:
        """True when the server is up and has this model pulled."""
        try:
            tags = self._client.get("/api/tags", timeout=5.0).json()
        except (httpx.HTTPError, ValueError):
            return False
        names = {m.get("name", "") for m in tags.get("models", [])}
        return self.model in names or f"{self.model}:latest" in names


class OpenAICompatLLM:
    """Any server that speaks the OpenAI chat-completions API with JSON-schema output."""

    def __init__(self, model: str, base_url: str, api_key: str = "", timeout: float = 120.0):
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout)

    def ask(
        self, prompt: str, schema: dict[str, Any], images: Sequence[bytes] = ()
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for img in images:
            uri = "data:image/jpeg;base64," + base64.b64encode(img).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": uri}})
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema, "strict": True},
            },
        }
        try:
            response = self._client.post("/chat/completions", json=body)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise LLMError(
                f"LLM API {exc.response.status_code}: {exc.response.text[:200]}"
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"Cannot reach the LLM API: {exc}") from exc
        return _parse(response.json()["choices"][0]["message"]["content"])
