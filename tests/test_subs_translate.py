import json
from types import SimpleNamespace

import pytest

from lss.slots.client import SlotError
from lss.subs.cues import Unit
from lss.subs.lines import RULES
from lss.subs.translate import DeeplTranslator, LocalLlmTranslator, TranslateError, env_chat, left_over, load_glossary

JA = RULES["ja"]


def units(n, lang="en"):
    return [Unit(i, i + 1.0, f"line {i}", lang) for i in range(n)]


class FakeChat:
    """Answers with `T<id>` for every requested line; `break_first` replies return wrong ids."""

    def __init__(self, break_first=0):
        self.calls, self.broken = [], break_first

    def __call__(self, messages, *, json_schema, **kw):
        body = json.loads(messages[1]["content"])
        self.calls.append((body, json_schema, kw, messages[0]["content"]))
        ids = [x["id"] for x in body["lines"]]
        if self.broken:
            self.broken -= 1
            ids = [ids[0]] * len(ids)
        data = {"lines": [{"id": i, "text": f"T{i}"} for i in ids]}
        return SimpleNamespace(json=lambda: data)


def test_llm_batches_with_neighbour_context():
    chat = FakeChat()
    assert LocalLlmTranslator(chat).translate(units(15), "ja", JA) == [f"T{i}" for i in range(15)]
    first, second = chat.calls[0][0], chat.calls[1][0]
    assert first["context_before"] == [] and first["context_after"] == ["line 12", "line 13", "line 14"]
    assert second["context_before"] == ["line 9", "line 10", "line 11"]
    schema = chat.calls[1][1]["properties"]["lines"]
    assert schema["minItems"] == schema["maxItems"] == 3
    assert chat.calls[0][2]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "Japanese" in chat.calls[0][3]


def test_llm_prompt_asks_for_complete_natural_lines():
    chat = FakeChat()
    LocalLlmTranslator(chat).translate(units(1), "ja", JA)
    system = chat.calls[0][3]
    assert "no word left in the source language" in system and "fillers" in system
    assert "no spaces between phrases" in system


def test_llm_retries_once_for_untranslated_words():
    replies = [["ねえ guys、元気？"], ["ねえみんな、元気？"]]
    systems = []

    def chat(messages, **kw):
        systems.append(messages[0]["content"])
        return SimpleNamespace(json=lambda: {"lines": [{"id": 0, "text": replies[len(systems) - 1][0]}]})

    unit = [Unit(0, 1, "hey guys, how are you on YouTube", "en")]
    assert LocalLlmTranslator(chat).translate(unit, "ja", JA) == ["ねえみんな、元気？"]
    assert len(systems) == 2 and "guys" in systems[1]
    assert left_over("see it on YouTube", "YouTubeで見て", "ja") == []
    assert left_over("hey guys", "hey guys", "en") == []


def test_llm_wrong_ids_retry_then_line_by_line():
    chat = FakeChat(break_first=2)
    assert LocalLlmTranslator(chat).translate(units(2), "ja", JA) == ["T0", "T1"]
    assert [len(c[0]["lines"]) for c in chat.calls] == [2, 2, 1, 1]


def test_llm_gives_up_on_empty_text():
    chat = lambda *a, **k: SimpleNamespace(json=lambda: {"lines": [{"id": 0, "text": " "}]})  # noqa: E731
    with pytest.raises(TranslateError, match="line 0"):
        LocalLlmTranslator(chat).translate(units(1), "ja", JA)


def test_llm_unreachable():
    def chat(*a, **k):
        raise SlotError("refused")

    with pytest.raises(TranslateError, match="refused"):
        LocalLlmTranslator(chat).translate(units(1), "ja", JA)


def test_glossary(tmp_path):
    f = tmp_path / "g.yaml"
    f.write_text("cat: {ja: ねこ, en: cat}\nTürkiye: トルコ\nhat: {en: hat}\n", encoding="utf-8")
    glossary = load_glossary(f, "ja")
    assert glossary == {"cat": "ねこ", "Türkiye": "トルコ"}
    chat = FakeChat()
    LocalLlmTranslator(chat, glossary).translate([Unit(0, 1, "a Cat in category", "en")], "ja", JA)
    LocalLlmTranslator(chat, glossary).translate([Unit(0, 1, "category", "en")], "ja", JA)
    assert chat.calls[0][0]["glossary"] == {"cat": "ねこ"}
    assert "glossary" not in chat.calls[1][0]
    assert load_glossary(None, "ja") == {}


def test_deepl_request_and_order():
    sent = []

    def post(url, headers, body):
        sent.append((url, headers, body))
        return {"translations": [{"text": t.upper()} for t in body["text"]]}

    mixed = [Unit(0, 1, "a", "en"), Unit(1, 2, "b", "xx"), Unit(2, 3, "c", "en")]
    assert DeeplTranslator("k:fx", post=post).translate(mixed, "en", JA) == ["A", "B", "C"]
    url, headers, body = sent[0]
    assert url == "https://api-free.deepl.com/v2/translate"
    assert headers == {"Authorization": "DeepL-Auth-Key k:fx"}
    assert body["text"] == ["a", "c"] and body["source_lang"] == "EN" and body["target_lang"] == "EN-US"
    assert "source_lang" not in sent[1][2]


def test_deepl_batches_key_and_bad_reply():
    sizes = []

    def post(url, headers, body):
        sizes.append(len(body["text"]))
        return {"translations": [{"text": "x"}] * len(body["text"])}

    DeeplTranslator("k", post=post).translate(units(60), "ja", JA)
    assert sizes == [50, 10]
    with pytest.raises(TranslateError, match="DEEPL_API_KEY"):
        DeeplTranslator("")
    with pytest.raises(TranslateError, match="0 translations"):
        DeeplTranslator("k", post=lambda *a: {}).translate(units(1), "ja", JA)


def test_env_chat_unset():
    assert env_chat({}) is None
