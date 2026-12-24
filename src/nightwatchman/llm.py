"""Language/vision model backends.

Both backends do one thing: send a prompt, optional JPEG images and a JSON
schema, and return a dict that matches the schema. Everything else in the
project talks to the ``LLM`` protocol, so tests use a fake and never need a
model.
"""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from collections.abc import Sequence
from pathlib import Path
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


def _copy(answer: dict[str, Any]) -> dict[str, Any]:
    copied: dict[str, Any] = json.loads(json.dumps(answer))
    return copied


class RecordedLLM:
    """Remembers every answer a model gives and replays it for the same question.

    A question is the model name, the prompt, the schema and the exact image
    bytes. Replays over recorded footage are deterministic, so the second run
    of an eval or a demo asks questions that were already answered: with this
    wrapper it costs nothing and needs no model running. Only questions never
    seen before reach the model, and with ``offline=True`` not even those do.

    The recording is a JSON-lines file that can be committed next to the eval
    cases, so the published numbers can be re-derived on a machine with no GPU.
    Each line also keeps how long the model originally took, and a replay
    reports that time instead of pretending the answer was instant.
    """

    def __init__(self, inner: LLM, path: str | Path, *, offline: bool = False) -> None:
        self.inner = inner
        self.model = inner.model
        self.path = Path(path)
        self.offline = offline
        self.hits = 0
        self.misses = 0
        self.replayed_ms = 0  # original duration of the last answer, if it was a replay
        self._lock = threading.Lock()
        self._answers: dict[str, tuple[dict[str, Any], int]] = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    self._answers[row["key"]] = (row["answer"], int(row.get("ms", 0)))

    def key(self, prompt: str, schema: dict[str, Any], images: Sequence[bytes]) -> str:
        digest = hashlib.sha256()
        for part in (self.model, prompt, json.dumps(schema, sort_keys=True)):
            digest.update(part.encode())
            digest.update(b"\x00")
        for image in images:
            digest.update(hashlib.sha256(image).digest())
        return digest.hexdigest()[:32]

    def ask(
        self, prompt: str, schema: dict[str, Any], images: Sequence[bytes] = ()
    ) -> dict[str, Any]:
        key = self.key(prompt, schema, images)
        with self._lock:
            known = self._answers.get(key)
        if known is not None:
            self.hits += 1
            self.replayed_ms = known[1]
            return _copy(known[0])
        self.replayed_ms = 0
        if self.offline:
            raise LLMError("offline: this question has no recorded answer")
        started = time.perf_counter()
        # Errors propagate and are never recorded. The copy keeps the recording
        # safe from a caller that changes the dict it was handed.
        answer = _copy(self.inner.ask(prompt, schema, images))
        ms = int((time.perf_counter() - started) * 1000)
        self.misses += 1
        with self._lock:
            self._answers[key] = (answer, ms)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                row = {"key": key, "model": self.model, "ms": ms, "answer": answer}
                f.write(json.dumps(row) + "\n")
        return _copy(answer)
