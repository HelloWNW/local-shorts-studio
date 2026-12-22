import json
from types import SimpleNamespace

import pytest

from lss.slots.client import SlotError
from lss.subs.cues import Unit
from lss.subs.lines import RULES
from lss.subs.situation import Situation, situation_from
from lss.subs.translate import (
    SPEAKER_RULE,
    DeeplTranslator,
    LocalLlmTranslator,
    TranslateError,
    env_chat,
    left_over,
    load_glossary,
    localize,
    lost_variants,
    shorten_lines,
)

JA = RULES["ja"]


def units(n, lang="en"):
    return [Unit(i, i + 1.0, f"line {i}", lang) for i in range(n)]


def is_check(schema):
    return "flagged" in schema["properties"]


class FakeChat:
    """Answers with `T<id>` for every requested line; `break_first` replies return wrong ids. The check pass finds
    nothing (its calls go to `checks`)."""

    def __init__(self, break_first=0):
        self.calls, self.broken, self.checks = [], break_first, []

    def __call__(self, messages, *, json_schema, **kw):
        body = json.loads(messages[1]["content"])
        if is_check(json_schema):
            self.checks.append((body, json_schema, messages[0]["content"]))
            return SimpleNamespace(json=lambda: {"flagged": []})
        self.calls.append((body, json_schema, kw, messages[0]["content"]))
        ids = [x["id"] for x in body["lines"]]
        if self.broken:
            self.broken -= 1
            ids = [ids[0]] * len(ids)
        data = {"lines": [{"id": i, "text": f"T{i}"} for i in ids]}
        return SimpleNamespace(json=lambda: data)


def test_llm_one_call_for_a_short_video_then_batches_with_neighbour_context():
    chat = FakeChat()
    assert LocalLlmTranslator(chat).translate(units(15), "ja", JA) == [f"T{i}" for i in range(15)]
    assert len(chat.calls) == 1 and len(chat.calls[0][0]["lines"]) == 15
    chat = FakeChat()
    assert LocalLlmTranslator(chat).translate(units(45), "ja", JA) == [f"T{i}" for i in range(45)]
    first, second = chat.calls[0][0], chat.calls[1][0]
    assert first["context_before"] == []
    assert first["context_after"] == [{"text": f"line {k}", "speaker": None} for k in (40, 41, 42)]
    assert second["context_before"] == [{"text": f"line {k}", "speaker": None} for k in (37, 38, 39)]
    schema = chat.calls[1][1]["properties"]["lines"]
    assert schema["minItems"] == schema["maxItems"] == 5
    assert chat.calls[0][2]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "Japanese" in chat.calls[0][3]
    assert all("max_chars" not in line for line in chat.calls[0][0]["lines"])
    assert "max_chars" not in chat.calls[0][3]
    assert len(chat.checks) == 2  # one check pass per batch


def test_llm_prompt_asks_for_complete_natural_lines():
    chat = FakeChat()
    LocalLlmTranslator(chat).translate(units(1), "ja", JA)
    system = chat.calls[0][3]
    assert "Translate short-video subtitles into natural Japanese" in system
    assert "Do not end lines with 。" in system and "max_chars" not in system


def test_translation_thinking_is_per_job_and_records_the_reply(tmp_path):
    requests = []
    traced = []

    def chat(messages, *, json_schema, **kwargs):
        requests.append(kwargs)
        result = SimpleNamespace(
            content='{"lines":[{"id":0,"text":"T0"}]}',
            model="gemma-translation",
            usage={"completion_tokens": 3},
            finish_reason="stop",
            reasoning="short internal note" if kwargs["chat_template_kwargs"]["enable_thinking"] else None,
            json=lambda: {"lines": [{"id": 0, "text": "T0"}]},
        )
        callback = kwargs.get("trace_callback")
        if callback:
            callback(result)
        return result

    for enabled in (False, True):
        LocalLlmTranslator(chat, review=False, translation_thinking=enabled, trace_callback=traced.append).translate(
            units(1), "ja", JA
        )

    assert [x["chat_template_kwargs"] for x in requests] == [{"enable_thinking": False}, {"enable_thinking": True}]
    assert [x.reasoning for x in traced] == [None, "short internal note"]


def test_llm_retries_once_for_untranslated_words():
    replies = [["ねえ guys、元気？"], ["ねえみんな、元気？"]]
    systems = []

    def chat(messages, **kw):
        if is_check(kw["json_schema"]):
            return SimpleNamespace(json=lambda: {"flagged": []})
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
    chat = lambda *a, **k: SimpleNamespace(json=lambda: {"lines": [{"id": 0, "text": " "}], "flagged": []})  # noqa: E731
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


# ---------- localization with the situation (issue #50) ----------

SCENE = {
    "situation": "A woman strokes her grey cat with both hands at once; the cat melts. Owner and pet at home.",
    "setting": "living room",
    "frames": [{"t": 0.5, "description": "A woman sits on a sofa with a grey cat."},
               {"t": 2.5, "description": "She strokes the cat with both hands; it closes its eyes."}],
}  # fmt: skip


def test_situation_from_scene_meta_and_comments():
    s = situation_from(SCENE, {"title": "my cat"}, ["lol the face", "", "c3", "c4", "c5", "c6"], joke="it melts")
    assert s.brief.startswith("A woman strokes") and s.title == "my cat" and s.joke == "it melts"
    assert s.comments == ("lol the face", "c3", "c4", "c5", "c6")
    assert s.seen(2.0, 3.0) == "She strokes the cat with both hands; it closes its eyes."
    assert s.seen(9.0, 10.0) == "She strokes the cat with both hands; it closes its eyes."  # the nearest frame
    old = situation_from({"setting": "kitchen", "action": "a dog jumps"})
    assert old.brief == "Setting: kitchen Action: a dog jumps"
    assert not Situation() and not situation_from(None).brief


def test_request_carries_situation_and_frame_notes():
    chat = FakeChat()
    situation = situation_from(SCENE, {"title": "my cat"}, ["the face lol"])
    LocalLlmTranslator(chat, situation=situation).translate([Unit(2.0, 3.0, "double pet!", "en")], "ja", JA)
    body, _, _, system = chat.calls[0]
    assert body["situation"].startswith("A woman strokes") and body["video_title"] == "my cat"
    assert body["top_viewer_comments"] == ["the face lol"]
    assert body["lines"][0]["seen"].startswith("She strokes the cat") and body["lines"][0]["time"] == "2.0-3.0 s"
    assert "teenager" in system and "max_chars" not in system
    assert chat.checks and chat.checks[0][0]["situation"].startswith("A woman")


def test_topic_alone_still_reaches_the_prompt():
    chat = FakeChat()
    LocalLlmTranslator(chat, topic="a title").translate(units(1), "ja", JA)
    assert chat.calls[0][0]["video_title"] == "a title"


class CheckChat:
    """Translates literally; the check pass answers from `fixes` (one reply per check call)."""

    def __init__(self, first, fixes):
        self.first, self.fixes, self.checks = first, list(fixes), []

    def __call__(self, messages, *, json_schema, **kw):
        body = json.loads(messages[1]["content"])
        if is_check(json_schema):
            self.checks.append((body, messages[0]["content"], json_schema))
            flagged = self.fixes.pop(0) if self.fixes else []
            return SimpleNamespace(json=lambda: {"flagged": flagged})
        return SimpleNamespace(json=lambda: {"lines": [{"id": x["id"], "text": self.first[x["id"]]}
                                                       for x in body["lines"]]})  # fmt: skip


def test_check_pass_rewrites_katakana_transliteration():
    chat = CheckChat(["ダブルペット！", "かわいい"], [[{"id": 0, "problem": "literal", "fix": "ダブルなでなで！"}]])
    tr = LocalLlmTranslator(chat, situation=situation_from(SCENE))
    out = tr.translate([Unit(2, 3, "double pet!", "en"), Unit(3, 4, "so cute", "en")], "ja", JA)
    assert out == ["ダブルなでなで！", "かわいい"]
    body, system, _ = chat.checks[0]
    assert body["lines"][0]["check"] == ["spelled out in katakana: ダブルペット"]
    assert "check" not in body["lines"][1] and body["lines"][0]["translation"] == "ダブルペット！"
    assert tr.checked == [{"id": 0, "source": "double pet!", "before": "ダブルペット！", "after": "ダブルなでなで！",
                           "problem": "literal"}]  # fmt: skip


def test_check_pass_repairs_chinese_and_refuses_worse_fixes():
    first = ["只剩一个了", "ねこ"]
    fixes = [
        [{"id": 1, "problem": "x", "fix": "cat"}],  # English for Japanese: refused
        [{"id": 0, "problem": "Chinese", "fix": "あと一つだけ"}],  # second round: only the Chinese line
    ]
    chat = CheckChat(first, fixes)
    out = LocalLlmTranslator(chat).translate([Unit(0, 1, "only one left", "en"), Unit(1, 2, "cat", "en")], "ja", JA)
    assert out == ["あと一つだけ", "ねこ"]
    assert len(chat.checks) == 2 and [x["id"] for x in chat.checks[1][0]["lines"]] == [0]
    assert chat.checks[1][2]["properties"]["flagged"]["minItems"] == 1
    assert "still has words" in chat.checks[1][1]


def test_check_failure_keeps_the_translation():
    def chat(messages, *, json_schema, **kw):
        if is_check(json_schema):
            raise SlotError("busy")
        return SimpleNamespace(json=lambda: {"lines": [{"id": 0, "text": "やあ"}]})

    tr = LocalLlmTranslator(chat)
    assert tr.translate(units(1), "ja", JA) == ["やあ"]
    assert "busy" in tr.checked[0]["error"]


def test_localize_is_the_shared_entry_point():
    chat = FakeChat()
    assert localize(chat, units(2), "en", situation=situation_from(SCENE)) == ["T0", "T1"]
    assert chat.calls[0][0]["situation"].startswith("A woman") and "English" in chat.calls[0][3]


def test_a_changed_last_repeat_gets_its_own_translation():
    """Review of build f4f2fb5: "Forking..." five times and "Forking him!" all became 「フォークで…」."""
    lines = [Unit(0, 1, "Forking...", "en"), Unit(1, 2, "Forking...", "en"), Unit(2, 3, "Forking him!", "en")]
    first = ["フォークで…", "フォークで…", "フォークで…"]
    chat = CheckChat(first, [[], [{"id": 2, "problem": "same", "fix": "刺しちゃえ！"}]])
    assert LocalLlmTranslator(chat).translate(lines, "ja", JA) == ["フォークで…", "フォークで…", "刺しちゃえ！"]
    body, system, _ = chat.checks[0]
    assert "build-up" in system and "same translation as line 0" in body["lines"][2]["check"][0]
    assert [x["id"] for x in chat.checks[1][0]["lines"]] == [2]  # asked again, only the line that lost its change


def test_only_related_lines_count_as_a_lost_change():
    assert lost_variants(["Yeah!", "Yes!"], ["やった！", "やった！"]) == {}
    assert lost_variants(["Forking...", "forking"], ["フォークで…", "フォークで…"]) == {}
    assert lost_variants(["Forking...", "Forking him!"], ["フォークで…", "フォークで！"]) == {1: 0}


def test_shorter_versions_of_subtitles():
    asked = {}

    def chat(messages, **kw):
        asked.update(json.loads(messages[1]["content"]), system=messages[0]["content"])
        data = {"lines": [{"id": 0, "text": "あの車最高！"}, {"id": 1, "text": "もっともっと長いせりふになった"}]}
        return SimpleNamespace(json=lambda: data)

    rows = [("look at that car", "やばい、あの車見て！最高じゃん！", 9), ("hi", "どうもこんにちは", 6)]
    assert shorten_lines(chat, rows, "ja") == ["あの車最高！", None]  # a longer "short" version is not taken
    assert "max_chars" not in asked["lines"][0] and "shorten" in asked["system"]
    assert "max_chars" not in asked["system"]


# ---------- speaker tags ----------


def voiced():
    """Identical text from two voices, as speech and as matched speech, plus unknown speech and a print-only caption."""
    return [
        Unit(0, 1, "No.", "en", voice="S1", kind="speech", context="No. Not today."),
        Unit(1, 2, "No.", "en", voice="S2", kind="matched_speech"),
        Unit(2, 3, "No.", "en", voice="S1", kind="speech"),
        Unit(3, 4, "Hmm", "en", voice=None, kind="speech"),
        Unit(4, 5, "TITLE", "en", voice="S2", kind="caption"),
    ]


def test_request_carries_the_voice_of_each_line_and_context_neighbour():
    tr = LocalLlmTranslator(FakeChat())
    us = voiced()
    messages, schema = tr.request(us, 1, 4, "ja", JA)
    body = json.loads(messages[1]["content"])
    assert [(x["id"], x.get("speaker", "absent")) for x in body["lines"]] == [(1, "S2"), (2, "S1"), (3, None)]
    assert body["lines"][1]["text"] == body["lines"][0]["text"] == "No."
    assert body["context_before"] == [{"text": "No.", "speaker": "S1"}]
    assert body["context_after"] == [{"text": "TITLE"}]  # print-only: no speaker key at all
    messages, _ = tr.request(us, 0, 1, "ja", JA)
    assert json.loads(messages[1]["content"])["lines"][0]["whole_sentence"] == "No. Not today."
    assert json.loads(messages[1]["content"])["lines"][0]["speaker"] == "S1"
    assert tr._line(us, 3, JA)["speaker"] is None and "speaker" not in tr._line(us, 4, JA)
    for target in ("ja", "en"):
        assert tr.request(us, 0, 1, target, JA)[0][0]["content"].count(SPEAKER_RULE) == 1
    assert "max_chars" not in messages[0]["content"] and "Do not end lines with 。" in messages[0]["content"]


def test_reversed_reply_is_matched_by_id_and_check_keeps_ids_and_speakers_at_an_offset():
    calls, checks = [], []

    def chat(messages, *, json_schema, **kw):
        body = json.loads(messages[1]["content"])
        if is_check(json_schema):
            checks.append((body, messages[0]["content"]))
            return SimpleNamespace(json=lambda: {"flagged": []})
        calls.append(body)
        rows = [{"id": x["id"], "text": f"T{x['id']}"} for x in reversed(body["lines"])]
        return SimpleNamespace(json=lambda: {"lines": rows})

    us = [Unit(k, k + 1, "No.", "en", voice=f"S{k % 2 + 1}") for k in range(45)]
    out = LocalLlmTranslator(chat).translate(us, "ja", JA)
    assert out == [f"T{k}" for k in range(45)]
    second, body = checks[1][0], calls[1]
    assert [x["id"] for x in second["lines"]] == list(range(40, 45))
    assert [x["speaker"] for x in second["lines"]] == [f"S{k % 2 + 1}" for k in range(40, 45)]
    assert [x["speaker"] for x in body["lines"]] == [f"S{k % 2 + 1}" for k in range(40, 45)]
    assert all(c[1].count(SPEAKER_RULE) == 1 for c in checks)


def test_bad_ids_retry_and_single_line_fallback_keep_original_ids_and_speakers():
    chat = FakeChat(break_first=2)
    us = [Unit(k, k + 1, "No.", "en", voice=v) for k, v in enumerate(["S1", "S2", None])]
    assert LocalLlmTranslator(chat).translate(us, "ja", JA) == ["T0", "T1", "T2"]
    sent = [[(x["id"], x["speaker"]) for x in c[0]["lines"]] for c in chat.calls]
    full = [(0, "S1"), (1, "S2"), (2, None)]
    assert sent == [full, full, [(0, "S1")], [(1, "S2")], [(2, None)]]
    assert chat.calls[3][0]["context_before"] == [{"text": "No.", "speaker": "S1"}]
    assert all(c[3].count(SPEAKER_RULE) == 1 for c in chat.calls)


def test_filtered_second_check_keeps_global_ids_and_speakers():
    fixes = [{"id": 41, "problem": "x", "fix": "あと一つ"}]
    us = [Unit(k, k + 1, "No.", "en", voice=f"S{k % 3}") for k in range(42)]
    first = ["ねこ"] * 41 + ["只剩一个了"]
    chat = CheckChat(first, [[], [], fixes])
    LocalLlmTranslator(chat).translate(us, "ja", JA)
    filtered = chat.checks[-1][0]["lines"]
    assert [x["id"] for x in filtered] == [41] and filtered[0]["speaker"] == "S2"
    assert chat.checks[-1][2]["properties"]["flagged"]["items"]["properties"]["id"]["enum"] == [41]


def test_leaked_tags_in_generation_are_retried_and_in_fixes_ignored():
    replies = iter(["S2のやあ", "S1: よう", "やあ", "よう"])  # first call leaks both ways, the retry is clean
    generated = []

    def chat(messages, *, json_schema, **kw):
        if is_check(json_schema):
            fix = {"id": 0, "problem": "p", "fix": "S2のやあ"}
            return SimpleNamespace(json=lambda: {"flagged": [fix]})
        body = json.loads(messages[1]["content"])
        generated.append(len(body["lines"]))
        rows = [{"id": x["id"], "text": next(replies)} for x in body["lines"]]
        return SimpleNamespace(json=lambda: {"lines": rows})

    tr = LocalLlmTranslator(chat)
    us = [Unit(0, 1, "hi", "en", voice="S1"), Unit(1, 2, "yo", "en", voice="S2")]
    assert tr.translate(us, "ja", JA) == ["やあ", "よう"]
    assert generated == [2, 2] and tr.checked == []  # the leaking fix was dropped, the valid line kept


def test_tag_match_is_whole_token():
    from lss.subs.translate import leaked_tags

    us = [Unit(0, 1, "a", voice="S1"), Unit(1, 2, "b", voice="S2")]
    assert leaked_tags("S10がやあ", "a", us) == []
    assert leaked_tags("S2: やあ", "a", us) == ["S2"]
    assert leaked_tags("やあ S1", "S1 a", us) == []  # the source itself says S1


def test_a_fix_leaking_a_voice_known_only_from_context_is_ignored():
    def chat(messages, *, json_schema, **kw):
        body = json.loads(messages[1]["content"])
        if is_check(json_schema):
            flagged = [{"id": 40, "problem": "p", "fix": "S1：それは違うと思うよ"}]
            rows = [x for x in flagged if any(line["id"] == x["id"] for line in body["lines"])]
            return SimpleNamespace(json=lambda: {"flagged": rows})
        rows = [{"id": x["id"], "text": "違うと思うよ"} for x in body["lines"]]
        return SimpleNamespace(json=lambda: {"lines": rows})

    us = [Unit(k, k + 1, "I don't think so.", "en", voice="S1" if k < 40 else "S2") for k in range(41)]
    tr = LocalLlmTranslator(chat)
    assert tr.translate(us, "ja", JA)[40] == "違うと思うよ" and tr.checked == []


@pytest.mark.parametrize("label", ["S1：S1を買ったよ", "S1: 買ったよ", "【S1】S1を買ったよ"])
def test_an_added_label_is_rejected_although_the_source_mentions_the_tag(label):
    replies = iter([label, "S1を買ったよ"])
    generated = []

    def chat(messages, *, json_schema, **kw):
        if is_check(json_schema):
            return SimpleNamespace(json=lambda: {"flagged": [{"id": 0, "problem": "p", "fix": label}]})
        generated.append(1)
        text = next(replies)
        return SimpleNamespace(json=lambda: {"lines": [{"id": 0, "text": text}]})

    tr = LocalLlmTranslator(chat)
    assert tr.translate([Unit(0, 1, "I bought the S1", "en", voice="S1")], "ja", JA) == ["S1を買ったよ"]
    assert len(generated) == 2 and tr.checked == []


def test_trace_identity_follows_voice_and_thinking_mode():
    def ids(voice, thinking):
        got = []

        def chat(messages, *, json_schema, trace_callback=None, **kw):
            result = SimpleNamespace(json=lambda: {"lines": [{"id": 0, "text": "T0"}]})
            trace_callback(result)
            return result

        LocalLlmTranslator(
            chat, review=False, translation_thinking=thinking, trace_callback=lambda r: got.append(r.trace_id)
        ).translate([Unit(0, 1, "No.", "en", voice=voice)], "ja", JA)
        return got[0]

    base = ids("S1", False)
    assert ids("S1", False) == base
    assert len({base, ids("S2", False), ids(None, False), ids("S1", True)}) == 4


@pytest.mark.parametrize(
    ("source", "label"),
    [
        ("I ordered the S3", "話者S3：注文したよ"),
        ("I ordered it", "Ｓ３：注文したよ"),
        ("I ordered the S3", "Ｓ３：注文したよ"),
        ("I ordered it", "S3: 注文したよ"),
    ],
)
def test_added_speaker_labels_of_any_width_are_rejected_in_generation_and_fixes(source, label):
    good = "S3を注文したよ" if "S3" in source else "注文したよ"
    replies = iter([label, good])
    generated = []

    def chat(messages, *, json_schema, **kw):
        if is_check(json_schema):
            return SimpleNamespace(json=lambda: {"flagged": [{"id": 0, "problem": "p", "fix": label}]})
        generated.append(1)
        text = next(replies)
        return SimpleNamespace(json=lambda: {"lines": [{"id": 0, "text": text}]})

    tr = LocalLlmTranslator(chat)
    assert tr.translate([Unit(0, 1, source, "en", voice="S3")], "ja", JA) == [good]
    assert len(generated) == 2 and tr.checked == []


def test_a_real_mention_of_a_tag_passes_in_either_width():
    from lss.subs.translate import leaked_tags

    us = [Unit(0, 1, "a", voice="S3")]
    assert leaked_tags("S3を注文したよ", "I ordered the S3", us) == []
    assert leaked_tags("Ｓ３を注文したよ", "I ordered the S3", us) == []
