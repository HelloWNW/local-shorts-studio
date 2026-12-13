"""Client for a Strata server in the text slot (docs/strata-text.md).

Strata speaks the same OpenAI-style chat API as llama-server, with these differences handled here:
- it serves exactly one model, loaded and unloaded through `/v1/load` and `/v1/unload`;
- every request except `/health` needs an API key;
- `response_format: json_schema` is a prompt plus a check, not a grammar. A reply that is not JSON comes back as
  HTTP 502, and a reply with wrong fields may come back as a success, so replies are checked and retried here.
"""

from __future__ import annotations

import json
from typing import Any

from lss.slots.client import ChatResult, LlamaClient, SlotError
from lss.slots.schema import validate

API_KEY_ENV = "LSS_STRATA_API_KEY"
JSON_TRIES = 3
RETRY_TEMPERATURE = 0.3  # a retry at temperature 0 would repeat the same reply


class StrataClient(LlamaClient):
    def __init__(
        self, base_url: str, *, timeout: float = 600.0, load_timeout: float = 600.0, api_key: str | None = None
    ):
        super().__init__(base_url, timeout=timeout, api_key=api_key)
        self.load_timeout = load_timeout

    def load(self, model: str) -> None:
        """Blocks until the model is loaded (llama-server answers at once and loads in the background)."""
        self._request("POST", "/v1/load", {"model": model}, timeout=self.load_timeout)

    def unload(self, model: str) -> None:
        self._request("POST", "/v1/unload", {"model": model})

    def chat(self, messages: list[dict], *, json_schema: dict | None = None, **kwargs: Any) -> ChatResult:
        if json_schema is None:
            return super().chat(messages, **kwargs)
        problem = ""
        for attempt in range(JSON_TRIES):
            if attempt:
                kwargs["temperature"] = max(kwargs.get("temperature", 0.0), RETRY_TEMPERATURE)
            try:
                result = super().chat(messages, json_schema=json_schema, **kwargs)
            except SlotError as e:
                # "incomplete" = max_tokens reached: asking again would be cut off again
                if "HTTP 502" not in str(e) or "incomplete" in str(e):
                    raise
                problem = str(e)
                continue
            try:
                errors = validate(result.json(), json_schema)
            except json.JSONDecodeError as e:
                errors = [f"not JSON: {e.msg}"]
            if not errors:
                return result
            problem = "; ".join(errors[:3])
        raise SlotError(f"{self.base_url}: no reply matching the JSON schema after {JSON_TRIES} tries: {problem}")
