"""Stdlib client for one llama.cpp server (`llm-<slot>`) in router mode.

Router mode (llama-server started with `--models-dir`, no `-m`) serves every model in the models
directory and loads them on request: `GET /models`, `POST /models/load`, `POST /models/unload`.
Chat goes through the OpenAI-compatible `/v1/chat/completions`, which llama-server extends with a
`timings` block (prompt/generation tokens per second).
"""

from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any


class SlotError(RuntimeError):
    """A slot is unreachable, refused a request, or a model failed to load."""


@dataclass(frozen=True)
class ModelInfo:
    id: str
    status: str  # loaded | loading | unloaded | failed (as reported by the server)


@dataclass(frozen=True)
class ChatResult:
    content: str
    model: str | None
    timings: dict[str, Any] = field(default_factory=dict)
    usage: dict[str, Any] = field(default_factory=dict)
    finish_reason: str | None = None  # "stop", or "length" for a reply cut off at max_tokens
    reasoning: str | None = None

    def json(self) -> Any:
        """Parse the reply as JSON (raises json.JSONDecodeError if it isn't)."""
        return json.loads(self.content)


def _sniff_mime(data: bytes) -> str:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def image_part(data: bytes, mime: str | None = None) -> dict:
    """An OpenAI `image_url` content part carrying the image inline as a data URL."""
    b64 = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime or _sniff_mime(data)};base64,{b64}"}}


def user_message(text: str, images: list[bytes] | tuple[bytes, ...] = ()) -> dict:
    """A user message; with images it uses the multi-part content form (text first)."""
    if not images:
        return {"role": "user", "content": text}
    return {"role": "user", "content": [{"type": "text", "text": text}, *(image_part(i) for i in images)]}


class LlamaClient:
    def __init__(self, base_url: str, *, timeout: float = 600.0, api_key: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._api_key = api_key

    # --- HTTP -------------------------------------------------------------------------------

    def _request(self, method: str, path: str, body: dict | None = None, timeout: float | None = None) -> Any:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base_url + path, data=data, method=method)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if self._api_key:
            req.add_header("Authorization", f"Bearer {self._api_key}")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            raise SlotError(f"{method} {path}: HTTP {e.code}: {_error_message(e.read())}") from e
        except (urllib.error.URLError, OSError) as e:
            raise SlotError(f"{method} {path}: {self.base_url} unreachable: {e}") from e
        try:
            return json.loads(raw) if raw else {}
        except ValueError as e:
            raise SlotError(f"{method} {path}: non-JSON response: {raw[:200]!r}") from e

    # --- health and models --------------------------------------------------------------------

    def health(self, timeout: float = 5.0) -> bool:
        try:
            self._request("GET", "/health", timeout=min(timeout, self.timeout))
        except SlotError:
            return False
        return True

    def models(self) -> list[ModelInfo]:
        try:
            data = self._request("GET", "/models")
        except SlotError as e:
            if "HTTP 404" in str(e):
                raise SlotError(f"{self.base_url} is not in router mode (start llama-server with --models-dir)") from e
            raise
        out = []
        for m in data.get("data", []):
            status = m.get("status")
            out.append(ModelInfo(m["id"], status.get("value", "") if isinstance(status, dict) else str(status or "")))
        return out

    def status(self, model: str) -> str:
        for m in self.models():
            if m.id == model:
                return m.status
        raise SlotError(f"model {model!r} not found in {self.base_url}/models")

    def loaded(self) -> list[str]:
        """Models that are resident or on their way (loading counts: it holds VRAM)."""
        return [m.id for m in self.models() if m.status in ("loaded", "loading")]

    def load(self, model: str) -> None:
        self._request("POST", "/models/load", {"model": model})

    def unload(self, model: str) -> None:
        self._request("POST", "/models/unload", {"model": model})

    def wait_loaded(self, model: str, *, timeout: float = 600.0, poll: float = 1.0) -> None:
        self._wait(model, lambda s: s == "loaded", "load", timeout, poll)

    def wait_unloaded(self, model: str, *, timeout: float = 120.0, poll: float = 0.5) -> None:
        self._wait(model, lambda s: s not in ("loaded", "loading"), "unload", timeout, poll)

    def _wait(self, model: str, done, what: str, timeout: float, poll: float) -> None:
        deadline = time.monotonic() + timeout
        while True:
            status = self.status(model)
            if done(status):
                return
            if status == "failed":
                raise SlotError(f"{what} of {model!r} failed on {self.base_url}")
            if time.monotonic() >= deadline:
                raise SlotError(f"{what} of {model!r} timed out after {timeout:g}s (status {status!r})")
            time.sleep(poll)

    # --- chat -----------------------------------------------------------------------------------

    def chat(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        json_schema: dict | None = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        **extra: Any,
    ) -> ChatResult:
        """One non-streaming chat completion. `json_schema` constrains the reply via grammar."""
        body: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
            **extra,
        }
        trace_callback = body.pop("trace_callback", None)
        if model:
            body["model"] = model
        if json_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "result", "strict": True, "schema": json_schema},
            }
        data = self._request("POST", "/v1/chat/completions", body)
        try:
            content = data["choices"][0]["message"]["content"] or ""
            choice = data["choices"][0]
            message = choice["message"]
            finish = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError) as e:
            raise SlotError(f"unexpected chat response from {self.base_url}: {str(data)[:200]}") from e
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        result = ChatResult(
            content,
            data.get("model"),
            data.get("timings") or {},
            data.get("usage") or {},
            finish,
            reasoning if isinstance(reasoning, str) else None,
        )
        if trace_callback is not None:
            trace_callback(result)
        return result


def _error_message(raw: bytes) -> str:
    try:
        err = json.loads(raw).get("error")
    except (ValueError, AttributeError):
        return raw.decode(errors="replace")[:200]
    if isinstance(err, dict):
        return str(err.get("message", err))
    return str(err)
