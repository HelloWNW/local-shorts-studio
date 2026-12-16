"""Schema-constrained LLM calls: transport retries, validation, one repair round, timings."""

from __future__ import annotations

import contextlib
import functools
import json
import os
import time
from collections.abc import Callable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lss.config import Config
from lss.slots.check import validate
from lss.slots.client import SlotError, user_message
from lss.slots.manager import SlotManager

TEXT_URL_ENV, VISION_URL_ENV = "LSS_LLM_TEXT_URL", "LSS_LLM_VISION_URL"
TRANSPORT_TRIES = 3
# Debugging aid: keep the exact messages and raw replies of one script, to try the same input on another model.
TRACE_DIR_ENV, TRACE_LANG_ENV = "LSS_LLM_TRACE_DIR", "LSS_LLM_TRACE_LANG"  # language: ja unless set
_trace: ContextVar[Path | None] = ContextVar("lss_llm_trace", default=None)
Check = Callable[[Any], list[str]]


class BrainError(RuntimeError):
    """An LLM stage failed. `retryable`: a slot problem (try the job again later), not bad input."""

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


@dataclass(frozen=True)
class Reply:
    data: Any
    model: str
    calls: list[dict] = field(default_factory=list)  # one timing record per request, repairs included


def _default_config() -> Config:
    """Without a config.yaml: llm-a serves the text model, llm-b the vision model."""
    gpus = {
        f"gpu{i}": {"uuid": f"GPU-00000000-0000-0000-0000-{i:012d}", "slot": f"llm-{s}"} for i, s in enumerate("ab")
    }
    return Config.model_validate(
        {
            "gpus": gpus,
            "placement": {"text_llm": ["gpu0"], "vlm": ["gpu1"], "asr": ["cpu"]},
            "models": {
                "text_llm": {"file": "text-llm/model.gguf"},
                "vlm": {"file": "vlm/model.gguf", "mmproj": "vlm/mmproj.gguf"},
            },
        }
    )


def open_slots(
    cfg: Config | None = None,
    *,
    env: Mapping[str, str] | None = None,
    default_url: Callable[[str], str] = lambda slot: f"http://{slot}:8080",
    **manager_options: Any,
) -> SlotManager:
    """Slot manager for the LLM stages. Slots are reached by service name unless `default_url` says otherwise.

    LSS_LLM_TEXT_URL / LSS_LLM_VISION_URL replace the URL of the task's first-choice slot (e.g. an SSH tunnel).
    """
    env = os.environ if env is None else env
    cfg = cfg or _default_config()
    urls = {g.slot: default_url(g.slot) for g in cfg.gpus.values()}
    set_by: dict[str, str] = {}
    for task, var in (("text_llm", TEXT_URL_ENV), ("vlm", VISION_URL_ENV)):
        url = (env.get(var) or "").strip()
        if not url:
            continue
        if not url.startswith(("http://", "https://")):
            raise ValueError(f"{var} must be an http(s) URL")
        slot = cfg.gpus[getattr(cfg.placement, task)[0]].slot
        if slot in set_by and urls[slot] != url:
            raise ValueError(f"{set_by[slot]} and {var} differ, but both tasks run on {slot}")
        urls[slot], set_by[slot] = url, var
    return SlotManager(cfg, urls, **manager_options)


def _is_client_error(e: SlotError) -> bool:
    return ": HTTP 4" in str(e)  # the server refused the request itself: sending it again won't help


def traced_script(write_script: Callable) -> Callable:
    """With $LSS_LLM_TRACE_DIR set, record the first script written in $LSS_LLM_TRACE_LANG (one file, never more)."""

    @functools.wraps(write_script)
    def wrapper(job_dir, slots, lang, **options):
        with _trace_to(Path(job_dir).name, lang):
            return write_script(job_dir, slots, lang, **options)

    return wrapper


@contextlib.contextmanager
def _trace_to(job: str, lang: str) -> Iterator[None]:
    folder, path = os.environ.get(TRACE_DIR_ENV), None
    if folder and lang == (os.environ.get(TRACE_LANG_ENV) or "ja"):
        with contextlib.suppress(OSError):  # a trace that cannot be written must not fail the job
            Path(folder).mkdir(parents=True, exist_ok=True)
            if not any(Path(folder).glob(f"*_{lang}_script.md")):
                path = Path(folder) / f"{job}_{lang}_script.md"
                path.write_text(f"# LLM input and raw replies: {lang} script of job {job}\n", encoding="utf-8")
    token = _trace.set(path)
    try:
        yield
    finally:
        _trace.reset(token)


def _record(step: str, round_: str, model: str, messages: list[dict], schema: dict, reply: str) -> None:
    path = _trace.get()
    if not path:
        return

    def text(content: Any) -> str:
        if isinstance(content, str):
            return content
        return "\n".join(part.get("text") or "[image]" for part in content)

    out = [f"\n## Step: {step} ({round_}), model {model}\n"]
    out += [f"\n### {m['role']}\n\n~~~~text\n{text(m['content'])}\n~~~~\n" for m in messages]
    out.append(f"\n### JSON schema the reply must follow\n\n~~~~json\n{json.dumps(schema, ensure_ascii=False)}\n~~~~\n")
    out.append(f"\n### Raw reply\n\n~~~~text\n{reply}\n~~~~\n")
    with contextlib.suppress(OSError), path.open("a", encoding="utf-8") as f:
        f.write("".join(out))


def ask(
    slots: SlotManager,
    task: str,
    messages: list[dict],
    schema: dict,
    *,
    step: str,
    check: Check | None = None,
    advise: Check | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.3,
    retry_wait: float = 10.0,
) -> Reply:
    """Ask the slot serving `task` for JSON matching `schema`.

    Transport errors are retried on a freshly acquired slot. A reply that is not valid JSON, breaks the schema or
    fails `check` (a list of problems) gets one repair round that shows the model its own reply and the problems.
    `advise` works like `check`, but its problems never fail the call: if the repair doesn't help, the reply stands.
    """
    calls: list[dict] = []
    usable: Reply | None = None
    convo = list(messages)
    problems: list[str] = []
    for round_ in ("first", "repair"):
        result, model = _chat(slots, task, convo, schema, step, round_, calls, max_tokens, temperature, retry_wait)
        _record(step, round_, model, convo, schema, result.content)
        try:
            data = result.json()
            problems = validate(data, schema) or (check(data) if check else [])
            if not problems:
                usable = Reply(data, model, calls)
                problems = advise(data) if advise else []
        except json.JSONDecodeError as e:
            problems = [f"not valid JSON ({e.msg}); the reply may have been cut off, so write less"]
        if not problems:
            break
        convo = [
            *messages,
            {"role": "assistant", "content": result.content},
            user_message(
                "Your reply has problems:\n- " + "\n- ".join(problems[:8]) + "\nSend the corrected JSON only."
            ),
        ]
    if usable:
        return usable
    raise BrainError(f"{step}: no usable reply after a repair round: {'; '.join(problems[:3])}", retryable=True)


def _chat(slots, task, convo, schema, step, round_, calls, max_tokens, temperature, retry_wait):
    for attempt in range(1, TRANSPORT_TRIES + 1):
        try:
            lease = slots.acquire(task)
            t0 = time.monotonic()
            result = lease.chat(
                convo,
                json_schema=schema,
                max_tokens=max_tokens,
                temperature=temperature,
                chat_template_kwargs={"enable_thinking": False},
            )
        except SlotError as e:
            if _is_client_error(e) or attempt == TRANSPORT_TRIES:
                raise BrainError(f"{step}: {e}", retryable=not _is_client_error(e)) from e
            if "incomplete" not in str(e):  # a reply cut off at max_tokens: the server is fine, ask again now
                time.sleep(retry_wait * attempt)
            continue
        t = result.timings
        calls.append(
            {
                "step": step,
                "round": round_,
                "slot": lease.slot,
                "sec": round(time.monotonic() - t0, 2),
                "prompt_tokens": t.get("prompt_n"),
                "tokens": t.get("predicted_n"),
                "tokens_per_sec": round(t["predicted_per_second"], 1) if t.get("predicted_per_second") else None,
            }
        )
        return result, lease.model
    raise AssertionError("unreachable")


def recording_chat(slots: SlotManager, task: str, step: str, calls: list[dict]) -> Callable[..., Any]:
    """A plain chat call (the signature of `lss.slots.manager.Lease.chat`) for code outside the brain, such as the
    shared translation (lss.subs.translate), that still lands in this stage's timings and trace. Calls with a check
    schema (`flagged`) are recorded as `<step>check`."""

    def chat(messages: list[dict], **kwargs: Any) -> Any:
        schema = kwargs.get("json_schema") or {}
        name = f"{step}check" if "flagged" in (schema.get("properties") or {}) else step
        lease = slots.acquire(task)
        t0 = time.monotonic()
        result = lease.chat(messages, **kwargs)
        t = result.timings
        calls.append(
            {
                "step": name,
                "round": "first",
                "slot": lease.slot,
                "sec": round(time.monotonic() - t0, 2),
                "prompt_tokens": t.get("prompt_n"),
                "tokens": t.get("predicted_n"),
                "tokens_per_sec": round(t["predicted_per_second"], 1) if t.get("predicted_per_second") else None,
            }
        )
        _record(name, "first", lease.model, messages, schema, result.content)
        return result

    return chat


def timings(t0: float, calls: list[dict], **steps: float) -> dict:
    """`timings` block of a stage's JSON: total wall time, other steps, and every LLM request."""
    return {"total_sec": round(time.monotonic() - t0, 2), **{k: round(v, 2) for k, v in steps.items()}, "llm": calls}


def obj(**props: dict) -> dict:
    """JSON-schema object with every property required and nothing else allowed."""
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def arr(items: dict, *, min_items: int = 0, max_items: int | None = None) -> dict:
    out: dict = {"type": "array", "items": items, "minItems": min_items}
    return out if max_items is None else {**out, "maxItems": max_items}


STR: dict = {"type": "string"}
NUM: dict = {"type": "number"}


def enum(*values: str) -> dict:
    return {"type": "string", "enum": list(values)}
