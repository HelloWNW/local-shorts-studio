"""Job folders and a scripted LLM for the lss.brain tests (no model, no network)."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

from lss.brain import open_slots
from slots_fake import FakeLlama


def sentence(start: float, end: float, text: str) -> dict:
    return {"start": float(start), "end": float(end), "text": text}


def transcript(sentences: list[dict], *, duration: float = 60.0, words: list[dict] | None = None, **extra) -> dict:
    return {
        "language": "en" if sentences else None,
        "speechless": not sentences,
        "speech_ratio": 0.5 if sentences else 0.0,
        "duration_sec": duration,
        "sentences": sentences,
        "words": words or [],
        "cues": [],
        **extra,
    }


def make_job(root: Path, asr: dict, *, meta: dict | None = None, comments: list | None = None, **files) -> Path:
    """`files`: extra JSON files, with __ for the slash (scene__scene={...})."""
    contents = {"asr/transcript": asr, "src/meta": meta or {}, "src/comments": comments or []}
    contents |= {k.replace("__", "/"): v for k, v in files.items()}
    for name, data in contents.items():
        path = root / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return root


class ScriptedLlama(FakeLlama):
    """Answers chat requests from a list of replies: a dict is sent as JSON, a string as is."""

    def __init__(self, models: list[str], replies: list):
        super().__init__(models)
        self._replies = list(replies)
        self.reply = self._next
        self.ran_out = False

    def _next(self, body: dict) -> str:
        if not self._replies:  # not JSON: the call fails at once instead of waiting for transport retries
            self.ran_out = True
            return "out of scripted replies"
        r = self._replies.pop(0)
        return r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)

    def prompts(self) -> list[str]:
        """Text of the last user message of every chat request."""
        out = []
        for body in self.calls("/v1/chat/completions"):
            content = body["messages"][-1]["content"]
            out.append(content if isinstance(content, str) else content[0]["text"])
        return out


@contextmanager
def fake_slots(text: list | None = None, vision: list | None = None):
    """(SlotManager, fake server). Text and vision have their own server; the fake returned is the one in use."""
    with ScriptedLlama(["text-llm"], text or []) as a, ScriptedLlama(["vlm"], vision or []) as b:
        env = {"LSS_LLM_TEXT_URL": a.url, "LSS_LLM_VISION_URL": b.url}
        yield open_slots(env=env, poll=0), (a if text is not None else b)
        for fake in (a, b):  # the test scripted the conversation it expected
            asked = [x.splitlines()[0][:50] for x in fake.prompts()]
            assert not fake.ran_out, f"the code asked more often than the test scripted: {asked}"
        assert not a._replies, f"scripted text replies left over: {a._replies}"
