"""LSS_LLM_TRACE_DIR keeps the prompts and raw replies of one script (no model, scripted replies)."""

from __future__ import annotations

import inspect

from brain_fixtures import fake_slots, make_job, transcript
from lss.brain import write_script
from lss.brain.llm import STR, _trace_to, ask, obj, user_message


def _ask_once(path, lang, word):
    with fake_slots(text=[{"text": word}]) as (slots, _), _trace_to(path, lang):
        ask(slots, "text_llm", [{"role": "system", "content": "be brief"}, user_message(f"say {word}")],
            obj(text=STR), step="plan")  # fmt: skip


def test_one_japanese_script_is_recorded(tmp_path, monkeypatch):
    monkeypatch.setenv("LSS_LLM_TRACE_DIR", str(tmp_path))
    _ask_once("job-en", "en", "hello")
    assert list(tmp_path.iterdir()) == []  # only ja unless told otherwise
    _ask_once("job1", "ja", "ねこ")
    _ask_once("job2", "ja", "いぬ")  # one example is enough
    assert [p.name for p in tmp_path.iterdir()] == ["job1_ja_script.md"]
    text = (tmp_path / "job1_ja_script.md").read_text(encoding="utf-8")
    assert all(x in text for x in ("## Step: plan (first)", "be brief", "say ねこ", '"text": "ねこ"'))
    assert "いぬ" not in text


def test_nothing_is_written_without_the_switch(tmp_path, monkeypatch):
    monkeypatch.delenv("LSS_LLM_TRACE_DIR", raising=False)
    _ask_once(tmp_path.name, "ja", "ねこ")
    assert list(tmp_path.iterdir()) == []


def test_write_script_keeps_its_signature(tmp_path):
    assert "voiceover" in inspect.signature(write_script).parameters
    assert make_job(tmp_path, transcript([])) and write_script.__name__ == "write_script"
