"""subs stage and ASS output."""

import json
import re
from types import SimpleNamespace

import pytest

from lss import cli
from lss.subs import SubsError, make_subs, run_subs
from lss.subs.ass import (
    Box,
    Layout,
    ass_escape,
    ass_time,
    build_ass,
    centre_zone,
    centred_texts,
    choose_y,
    color_words,
    highlight,
)
from lss.subs.burned import burned_in_zones, match_speech, overlay_texts, plan, same_text, zones
from lss.subs.cues import Unit
from lss.subs.lines import rules_for
from lss.subs.schedule import schedule

CUES = [{"start": 1.0, "end": 2.5, "text": "一行目\n二行目"}]


def style_row(ass, name):
    fmt = next(x for x in ass.splitlines() if x.startswith("Format: Name"))
    row = next(x for x in ass.splitlines() if x.startswith(f"Style: {name},"))
    keys = [k.strip() for k in fmt.split(":", 1)[1].split(",")]
    return dict(zip(keys, row.split(":", 1)[1].strip().split(","), strict=True))


def events(ass, style):
    """[(y, text)] of the events of one style."""
    out = []
    for row in ass.splitlines():
        if row.startswith("Dialogue:") and row.split(",")[3] == style:
            text = row.split(",", 9)[9]
            out.append((int(re.search(r"\\pos\(\d+,(\d+)\)", text)[1]), text))
    return out


def scene(**info):
    return {"burned_in_text": {"present": True, "region": None, **info}}


BANDS = Layout(top=250, bottom=90)


def test_layout_maps_clip_to_canvas():
    assert Layout().y(0.5) == 960
    assert BANDS.video_height == 1580
    assert BANDS.y(0.5) == 250 + 1580 / 2


def test_burned_in_zones_from_estimates():
    assert burned_in_zones(None, BANDS) == []
    assert burned_in_zones({"burned_in_text": {"present": False, "region": "top"}}, BANDS) == []
    start, end, (a, b) = burned_in_zones(scene(region="bottom"), Layout())[0]
    assert (start, end) == (0, float("inf")) and a > 1152 and b < 1920
    zones = burned_in_zones(scene(region="top", blocks=[{"y": 0.27}, {"y": 0.67}]), Layout())
    assert [round(a) for _, _, (a, b) in zones] == [round(y * 1920 - 0.055 * 1920) for y in (0.27, 0.67)]


def block(text, top, bottom, start, end, kind="subtitle"):
    """An ocr.json block (lss.ocr): the text, where it is and when, as OCR found it."""
    box = [0.2, top, 0.8, bottom]
    frames = [{"t": round(start + 0.1 + 0.2 * k, 3), "box": box} for k in range(round((end - start) / 0.2))]
    return {"text": text, "start": start, "end": end, "kind": kind, "box": box, "lines": 1, "frames": frames,
            "script": "Latn", "lang": None}  # fmt: skip


REEL = {  # a title all the time, captions of the speech, two notes (as found in a reel with English captions)
    "blocks": [
        block("POV: making friends", 0.25, 0.32, 0.0, 17.5, kind="title"),
        block("hey guys, do you have room for one more?", 0.64, 0.70, 0.1, 1.7),
        block("*old man sound*", 0.48, 0.55, 3.3, 4.5),
        block("so, where are you guys from?", 0.64, 0.68, 4.9, 5.7),
        block("they'll be talking about this for ages", 0.66, 0.71, 9.9, 11.3),
        block("*noises of pure adoration*", 0.33, 0.40, 14.7, 17.5),
        block("SALE", 0.05, 0.08, 0.0, 17.5, kind="scene"),
    ]
}


def test_zones_have_the_time_a_block_is_on_screen():
    found = zones(plan(REEL, "en"), None, Layout())
    assert [(a, b) for a, b, _ in found] == [
        (0.0, 17.5),
        (0.1, 1.7),
        (3.3, 4.5),
        (4.9, 5.7),
        (9.9, 11.3),
        (14.7, 17.5),
        (0, 17.5),
    ]
    top, bottom = found[1][2]
    assert top < 0.64 * 1920 and bottom > 0.70 * 1920


def covered(y, height, at, zones):
    return any(a <= at < b and min(y + height / 2, z[1]) > max(y - height / 2, z[0]) for a, b, z in zones)


@pytest.mark.parametrize(
    ("lang", "text", "height", "voice"),
    [("ja", "どこから来たの？", 106, 120), ("en", "So where are you from?", 93, 105)],
)
def test_texts_stay_clear_of_located_blocks_and_in_one_place(lang, text, height, voice):
    cues = [{"start": t, "end": t + 1, "text": text, "speaker": "A"} for t in (0.2, 4.8, 9.8)]
    captions = [{"start": t, "end": t + 1, "text": "voice", "kind": "narration"} for t in (2, 3, 6, 11.5, 14)]
    zones_ = zones(plan(REEL, lang), None, BANDS)  # nothing translated: all of it stays
    ass = build_ass(cues, lang, 17, layout=BANDS, zones=zones_, captions=captions)
    dialogue, narration = events(ass, "Dialogue"), events(ass, "Narration")
    for c, (y, _) in zip(cues, dialogue, strict=True):
        assert not covered(y, height, c["start"] + 0.5, zones_)
    for c, (y, _) in zip(captions, narration, strict=True):
        assert not covered(y, voice, c["start"] + 0.5, zones_)
    assert len({y for y, _ in dialogue}) == 1
    assert len({y for y, _ in narration}) == 1


def test_choose_y():
    def choose(want, burned=(), taken=(), height=200):
        as_zones = [[(0, 9, z) for z in zones] for zones in (burned, taken)]
        return choose_y(want, [Box(1, 2, height)], *as_zones, BANDS)

    # Never the middle of the picture (598 to 1324 px here): the nearer edge zone.
    assert choose(1300) == 1424 and choose(960) == 498 and choose(1500) == 1440
    assert choose(1300, burned=[(1320, 1540)]) + 100 <= 598
    assert choose(1300, taken=[(1400, 1500)]) + 100 <= 598
    assert choose(0) - 100 >= 250  # never on the title band
    assert choose(1900) + 100 <= 1540  # nor under the app's own UI
    # No free place: rather cover burned-in text than our own.
    assert choose(1300, burned=[(0, 1920)], taken=[(1000, 1540)]) + 100 <= 598
    assert choose_y(1300, [Box(1, 2, 200)], [(2, 9, (1320, 1540))], [], BANDS) == 1424  # not on screen yet


def test_same_text():
    assert same_text("Hey guys,\ndo you have room for one more?", "hey guys, do you have room for 1 more")
    assert same_text("They'll be talking about this for ages.", "they’ll be talking")  # shown word by word
    assert same_text("猫と一緒に開封してみた", "猫と一緒に開封")
    assert not same_text("ねぇ、あと一人入れる？", "hey guys, do you have room for one more?")
    assert not same_text("So where are you guys from?", "hey guys, do you have room for one more?")
    assert not same_text("We were making new friends over there", "POV: making friends in Türkiye")
    assert not same_text("...", "...")


def test_ocr_matches_only_source_words_at_the_same_time():
    room = Unit(0, 1.7, "Hey guys, do you have room for one more?")
    where = Unit(4.8, 5.8, "So where are you guys from?")
    ages = Unit(9.8, 11.2, "They'll be talking about this for ages.")
    entries = plan(REEL, "en")
    matches = match_speech(entries, [room, where, ages])
    assert [e["start"] for e in matches if e.get("reason") == "speech"] == [0.1, 4.9, 9.9]
    assert match_speech(entries, [Unit(7, 8, room.text)]) == entries
    captioned = [{**e, "text": "同じ訳"} for e in entries]
    assert match_speech(captioned, [Unit(0, 1.7, "同じ訳")]) == captioned


@pytest.mark.parametrize("region", [None, "top", "middle", "bottom"])
def test_texts_avoid_burned_in_text_and_each_other(region):
    # With the middle out of bounds, burned-in text at the top or bottom leaves one edge zone: one text at a time.
    at = 1 if region in (None, "middle") else 3
    captions = [{"start": at, "end": at + 1, "text": "*よいしょ*", "kind": "inner_voice", "speaker": "猫"}]
    zones = burned_in_zones(scene(region=region), BANDS)
    ass = build_ass(CUES, "ja", 5, layout=BANDS, zones=zones, captions=captions)
    (sub, _), (inner, text) = events(ass, "Dialogue")[0], events(ass, "InnerVoice")[0]
    assert at == 3 or abs(sub - inner) >= 170
    assert all(y < a or y > b for y in (sub, inner) for _, _, (a, b) in zones)
    assert "猫:" in text and "\\N*よいしょ*" in text


@pytest.mark.parametrize("style", ["standard", "emphasis"])
def test_ass(style):
    ass = build_ass(CUES, "ja", 5, style=style, layout=BANDS, title=["猫の社交界", "審査がゆるい"], credit="someone")
    assert "PlayResX: 1080\nPlayResY: 1920" in ass
    assert "Dialogue: 0,0:00:01.00,0:00:02.50,Dialogue," in ass and "一行目\\N二行目" in ass
    (y1, t1), (y2, _) = events(ass, "Title1")[0], events(ass, "Title2")[0]
    assert 0 < y1 < y2 < 250 and "猫の社交界" in t1
    assert "引用元: someone" in events(ass, "Credit")[0][1]
    assert style_row(ass, "Dialogue")["Fontname"] == "Noto Sans CJK JP"
    assert style_row(build_ass([], "en", 5, style=style), "Dialogue")["Fontname"] == "Noto Sans"


def test_legacy_position_cannot_move_speakers_to_the_top():
    top, bottom = (events(build_ass(CUES, "ja", 5, position=p), "Dialogue")[0][0] for p in ("top", "bottom"))
    assert top == bottom > 1200


def test_speaker_colours_are_stable():
    captions = [
        {"start": i, "end": i + 1, "text": "x", "kind": "inner_voice", "speaker": s} for i, s in enumerate("ABA")
    ]
    a, b, c = (
        re.search(r"\\c(&H\w+&)", t)[1] for _, t in events(build_ass([], "en", 5, captions=captions), "InnerVoice")
    )
    assert a == c != b


def test_long_line_gets_a_smaller_font():
    long, short = ([{"start": 0, "end": 1, "text": t, "kind": "emphasis"}] for t in ("あ" * 16, "成功"))
    assert "\\fs" in events(build_ass([], "ja", 5, captions=long), "Emphasis")[0][1].split("\\fscx")[0]
    assert "\\fs" not in events(build_ass([], "ja", 5, captions=short), "Emphasis")[0][1].split("\\fscx")[0]


def test_only_a_caption_gets_a_speaker_label_coloured_by_character():
    cues = [{**CUES[0], "speaker": "妻"}]
    captions = [{"start": 2, "end": 3, "text": "計算中", "kind": "inner_voice", "speaker": "妻"}]
    ass = build_ass(cues, "ja", 5, characters=["夫", "妻"], captions=captions)
    assert "妻:" not in events(ass, "Dialogue")[0][1]
    assert "{\\c&HFFC850&}妻:{\\c}\\N計算中" in events(ass, "InnerVoice")[0][1]  # second character, second colour


def test_keywords():
    assert color_words("the cat sat on catnip", ["Cat"], "&H1&") == "the {\\c&H1&}cat{\\c} sat on catnip"
    assert color_words("飼い主だった", ["だった"], "&H1&") == "飼い主{\\c&H1&}だった{\\c}"
    assert color_words("a{b}", [], "&H1&") == "a｛b｝"
    ass = build_ass([], "ja", 5, title=["飼い主だった"], keywords=["だった"])
    assert "飼い主{\\c&H441286&}だった" in events(ass.replace("Title1", "T"), "T")[0][1]


def test_highlight():
    assert highlight("まだ下手な子", 0) == "まだ{\\c&H4040FF&}下手{\\c}な子"
    assert highlight("は", 0) == "は"
    assert "{\\c&H00F0FF&}viewers{\\c}" in highlight("the viewers", 1)


def test_ass_details():
    assert ass_time(3661.239) == "1:01:01.24"
    assert ass_escape("{\\b1}x\\N") == "｛＼b1｝x＼N"
    with pytest.raises(ValueError, match="style"):
        build_ass([], "ja", 5, style="../x")
    with pytest.raises(ValueError, match="position"):
        build_ass([], "ja", 5, position="left")


def job(tmp_path, transcript, **files):
    for name, data in {"asr/transcript": transcript, **files}.items():
        p = tmp_path / f"{name}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data), encoding="utf-8")
    return tmp_path


class Fake:
    name = "fake"

    def __init__(self):
        self.seen = []

    def translate(self, units, target, rules):
        self.seen = [u.text for u in units]
        return ["やあ、猫さん"] * len(units)


SPEECH = {"language": "en", "duration_sec": 30, "cues": [{"start": 12, "end": 14, "text": "hi cats"}]}


def test_stage_writes_clip_time(tmp_path):
    d = job(tmp_path, SPEECH, **{"highlight/segments": {"segments": [{"start": 10, "end": 20}]}})
    res = run_subs(d, "ja", translator=Fake())
    saved = json.loads((d / "subs/cues.json").read_text(encoding="utf-8"))
    assert saved == res
    assert saved["cues"] == [{"start": 2.0, "end": 4.0, "text": "やあ、猫さん", "source_text": "hi cats"}]
    assert (saved["lang"], saved["source_lang"], saved["backend"]) == ("ja", "en", "fake")
    assert "00:00:02,000 --> 00:00:04,000" in (d / "subs/subs.srt").read_text(encoding="utf-8")
    assert "やあ、猫さん" in (d / "subs/subs.ass").read_text(encoding="utf-8")


def test_make_subs_loads_the_model_only_when_needed(tmp_path):
    asked = []
    reply = SimpleNamespace(json=lambda: {"lines": [{"id": 0, "text": "やあ"}], "flagged": []})
    slots = SimpleNamespace(acquire=lambda t: asked.append(t) or SimpleNamespace(chat=lambda *a, **k: reply))
    d = job(tmp_path, SPEECH)
    assert make_subs(d, slots, lang="en")["backend"] == "none" and asked == []
    assert make_subs(d, slots, lang="ja")["cues"][0]["text"] == "やあ" and asked == ["text_llm"] * 2  # + the check


def test_same_language_needs_no_translator(tmp_path, monkeypatch):
    monkeypatch.delenv("LSS_LLM_TEXT_URL", raising=False)
    res = run_subs(job(tmp_path, SPEECH), "en")
    assert res["backend"] == "none" and res["cues"][0]["text"] == "hi cats"


def test_japanese_punctuation_parts_use_proportional_timings_and_keep_claims():
    from lss.subs.restore import Sentence
    from lss.subs.stage import _expand_ja

    parent = Sentence(0, 0, 3, "hello", "en", "S1")
    rows = {0: type("Row", (), {"text": "hello", "fixes": [], "status": "ok", "reason": None})()}
    claim = type("Claim", (), {"start": 0, "end": 3})()
    pieces, _, assigned, texts = _expand_ja([parent], rows, {0: [claim]}, {0: "一、二二"}, "ja")
    assert [(p.start, p.end) for p in pieces] == [(0, 1), (1, 3)]
    assert texts == {0: "一、", 1: "二二"} and assigned == {0: [claim], 1: [claim]}


def test_japanese_short_source_piece_does_not_inherit_print_or_minimum_extension():
    from lss.subs.anchor import Placed
    from lss.subs.lines import rules_for
    from lss.subs.restore import Sentence
    from lss.subs.stage import _cap_ja_source_windows, placed_cues

    sentence = Sentence(0, 0.0, 0.4, "short", "en", "S1")
    placed = Placed(sentence, "b", 0.0, 1.15, (0.5, 0.5), "printed_caption", [[0.0, 1.15, [0.2, 0.2, 0.8, 0.3], []]])
    _cap_ja_source_windows([placed])
    cue = placed_cues(placed, "長い表示文です", "long printed caption", rules_for("ja"))[0]

    assert placed.end == 0.4 and placed.boxes[0][1] == 0.4
    assert cue["start"] == 0.0 and cue["end"] == 0.4


def test_japanese_source_window_keeps_and_clips_each_box_slice():
    from lss.subs.anchor import Placed
    from lss.subs.restore import Sentence
    from lss.subs.stage import _cap_ja_source_windows

    sentence = Sentence(0, 1.0, 3.0, "piece", "en", "S1")
    placed = Placed(
        sentence,
        "b",
        1.5,
        3.5,
        (0.5, 0.5),
        "printed_caption",
        [
            [0.0, 1.75, [0.1, 0.1, 0.2, 0.2], []],
            [1.75, 2.5, [0.3, 0.3, 0.4, 0.4], []],
            [2.5, 4.0, [0.5, 0.5, 0.6, 0.6], []],
        ],
    )

    _cap_ja_source_windows([placed])

    assert placed.end == 3.0
    assert placed.boxes == [
        [1.5, 1.75, [0.1, 0.1, 0.2, 0.2], []],
        [1.75, 2.5, [0.3, 0.3, 0.4, 0.4], []],
        [2.5, 3.0, [0.5, 0.5, 0.6, 0.6], []],
    ]


def test_japanese_source_window_does_not_end_before_zero_length_piece_start():
    from lss.subs.anchor import Placed
    from lss.subs.restore import Sentence
    from lss.subs.stage import _cap_ja_source_windows

    sentence = Sentence(0, 1.0, 1.0, "piece", "en", "S1")
    placed = Placed(sentence, "b", 1.5, 2.0, (0.5, 0.5), "printed_caption", [[1.5, 2.0, [], []]])

    _cap_ja_source_windows([placed])

    assert placed.end == placed.start == 1.5
    assert placed.boxes == []


def test_japanese_expansion_keeps_each_parent_voice_by_new_id_including_after_a_split():
    from lss.subs.restore import Sentence
    from lss.subs.stage import _expand_ja

    row = type("Row", (), {"text": "hello", "fixes": [], "status": "ok", "reason": None})()
    # S1 splits in two, S2 right after it stays whole, S1 again is merged into one group (short source)
    parents = [
        Sentence(0, 0, 3, "a", "en", "S1", [], 0),
        Sentence(1, 3, 5, "b", "en", "S2", [], 1),
        Sentence(2, 5, 5.6, "c", "en", "S1", [], 2),
        Sentence(3, 6, 8, "d", "en", None, [], 3),
    ]
    rows = {k: row for k in range(4)}
    texts = {0: "一、二二", 1: "三三", 2: "四、五、六", 3: "七"}
    pieces, out_rows, _, out_texts = _expand_ja(parents, rows, {k: [] for k in range(4)}, texts, "ja")
    assert [p.id for p in pieces] == list(range(len(pieces)))
    assert [(p.parent, p.voice) for p in pieces] == [(0, "S1"), (0, "S1"), (1, "S2"), (2, "S1"), (3, None)]
    assert [out_texts[p.id] for p in pieces] == ["一、", "二二", "三三", "四、五、六", "七"]
    assert set(out_rows) == {p.id for p in pieces}


@pytest.mark.parametrize(
    ("answer", "expected_times", "expected_texts"),
    [
        ("一、二二、三三三", [(0, 1.5), (1.5, 3)], ["一、二二、", "三三三"]),
        ("一三三、二二、三", [(0, 3)], ["一三三、二二、三"]),
        ("一一、二二、三三", [(0, 1), (1, 2), (2, 3)], ["一一、", "二二、", "三三"]),
    ],
)
def test_three_japanese_parts_apply_only_the_owner_min_a_examples(answer, expected_times, expected_texts):
    from lss.subs.restore import Sentence
    from lss.subs.stage import _expand_ja

    parent = Sentence(0, 0, 3, "hello", "en", "S1")
    rows = {0: type("Row", (), {"text": "hello", "fixes": [], "status": "ok", "reason": None})()}
    pieces, _, _, texts = _expand_ja([parent], rows, {0: []}, {0: answer}, "ja")
    assert [(p.start, p.end) for p in pieces] == expected_times
    assert [texts[i] for i in range(len(pieces))] == expected_texts


@pytest.mark.parametrize(
    ("duration", "answer", "expected"),
    [
        (2.0, "一、二", [(0.0, 1.0), (1.0, 2.0)]),  # equality is not short
        (0.6, "一、二、三", [(0.0, 0.6)]),  # short A folds repeatedly forward
        (4.0, "一、二、三、四四四四四四四", [(0.0, 1.2), (1.2, 4.0)]),  # 4+ parts
    ],
)
def test_min_a_handles_two_short_source_and_arbitrary_part_counts(duration, answer, expected):
    from lss.subs.restore import Sentence
    from lss.subs.stage import _expand_ja

    parent = Sentence(0, 5.0, 5.0 + duration, "hello", "en", "S1")
    row = type("Row", (), {"text": "hello", "fixes": [], "status": "ok", "reason": None})()
    pieces, _, _, texts = _expand_ja([parent], {0: row}, {0: []}, {0: answer}, "ja")
    assert [(p.start, p.end) for p in pieces] == [(5 + a, 5 + b) for a, b in expected]
    assert pieces[0].start == 5.0 and pieces[-1].end == 5.0 + duration
    assert all(texts[i].endswith(("、", "。")) or i == len(pieces) - 1 for i in range(len(pieces)))


def test_only_foreign_sentences_are_translated(tmp_path):
    w = [{"word": " hi", "start": 0, "end": 1}, {"word": "はい", "start": 1, "end": 2}]
    sentences = [{"words": [0, 1], "language": "en"}, {"words": [1, 2], "language": "ja"}]
    fake = Fake()
    res = run_subs(job(tmp_path, {"language": "en", "words": w, "sentences": sentences, "duration_sec": 2, "cues": [
        {"start": 0, "end": 2, "text": "", "words": [0, 2]}]}), "ja", translator=fake)  # fmt: skip
    assert fake.seen == ["hi"]
    assert [c["text"] for c in res["cues"]] == ["やあ、猫さん", "はい"]


def test_burned_in_text_is_translated_and_said_once(tmp_path):
    speech = {"language": "en", "duration_sec": 17.5, "cues": [
        {"start": 0.2, "end": 1.6, "text": "Hey guys, do you have room for one more?"},
        {"start": 7.0, "end": 8.0, "text": "Something only said"}]}  # fmt: skip
    d = job(tmp_path, speech, **{"ocr/ocr": REEL})
    fake = Fake()
    res = run_subs(d, "ja", translator=fake)
    # The spoken line the captions show is not subtitled twice. Speech and text in the picture are translated in one
    # call, in time order, so each line has its neighbours. Printed notes shown 3 s or less (rule d) are only blurred.
    assert [c["source_text"] for c in res["cues"]] == [x["text"] for x in speech["cues"]]
    assert res["matched_blocks"][0]["source_text"] == REEL["blocks"][1]["text"]
    long_ones = [REEL["blocks"][0]["text"], REEL["blocks"][6]["text"]]
    assert fake.seen == [*long_ones, *[x["text"] for x in speech["cues"]]]
    burned = res["burned_in"]
    # It says what the speech says: one speech message, translated once, drawn on the printed subtitle later.
    assert burned[1]["action"] == "keep" and burned[1]["reason"] == "speech"
    assert [b["reason"] for b in burned[2:6]] == ["unpaired_too_short"] * 4
    assert [c.get("placement") for c in res["cues"]] == [p["id"] for p in res["placements"]]
    assert [p["text"] for p in res["placements"]] == ["やあ、猫さん", "やあ、猫さん"]
    assert res["placements"][0]["boxes"][0][2] == [
        0.2,
        0.64,
        0.8,
        0.7,
    ]
    assert [p["case"] for p in res["placements"]] == ["b", "c"]
    assert burned[1]["source_lang"] == "en" and burned[1]["frames"][0] == {"t": 0.2, "box": [0.2, 0.64, 0.8, 0.7]}
    ass = (d / "subs/subs.ass").read_text(encoding="utf-8")
    # The fake returns the same target every time. That is never evidence of duplicate speech.
    assert ass.count("やあ、猫さん") == 4 and "blur" not in ass
    assert len(events(ass, "Dialogue")) == 2


def test_burned_in_text_the_viewer_reads_needs_no_translator(tmp_path, monkeypatch):
    monkeypatch.delenv("LSS_LLM_TEXT_URL", raising=False)
    d = job(tmp_path, {**SPEECH, "language": "en"}, **{"ocr/ocr": REEL})
    res = run_subs(d, "en")
    assert res["backend"] == "none" and {e["action"] for e in res["burned_in"]} == {"keep"}
    assert run_subs(job(tmp_path / "old", SPEECH), "en")["burned_in"] is None  # a job without the ocr stage


def test_speechless_writes_empty_files(tmp_path):
    d = job(tmp_path, {"language": None, "speechless": True, "cues": [], "duration_sec": 12})
    assert run_subs(d, "ja")["cues"] == []
    assert (d / "subs/subs.srt").read_text() == ""
    assert "[Events]" in (d / "subs/subs.ass").read_text(encoding="utf-8")


def test_errors(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("LSS_LLM_TEXT_URL", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SubsError, match="asr/transcript.json"):
        run_subs(tmp_path, "ja")
    assert cli.main(["subs", str(job(tmp_path, SPEECH)), "--lang", "ja"]) == 1
    assert "LSS_LLM_TEXT_URL" in capsys.readouterr().err
    assert cli.main(["subs", str(tmp_path), "--lang", "en"]) == 0


def test_translation_gets_the_situation_and_records_the_check(tmp_path):
    """Issue #50: the scene stage's brief, the frames, the title and the most liked comments reach the translator;
    what the check pass changed is kept in cues.json."""
    scene = {
        "situation": "A woman strokes her cat with both hands.",
        "frames": [{"t": 3.0, "description": "two hands"}],
    }
    comments = [{"text": "the face lol", "likes": 50}, {"text": "cute", "likes": 2}]
    d = job(tmp_path, SPEECH, **{"scene/scene": scene, "src/meta": {"title": "my cat"}, "src/comments": comments})
    bodies = []

    def chat(messages, *, json_schema, **kw):
        body = json.loads(messages[1]["content"])
        bodies.append(body)
        if "flagged" in json_schema["properties"]:
            return SimpleNamespace(json=lambda: {"flagged": [{"id": 0, "problem": "literal", "fix": "やあ、ねこたち"}]})
        return SimpleNamespace(json=lambda: {"lines": [{"id": 0, "text": "ハイキャッツ"}]})

    res = run_subs(d, "ja", chat=chat)
    first = bodies[0]
    assert first["situation"] == scene["situation"] and first["video_title"] == "my cat"
    assert first["top_viewer_comments"][0] == "the face lol" and first["lines"][0]["seen"] == "two hands"
    assert res["cues"][0]["text"] == "やあ、ねこたち"
    assert res["checked"][0]["before"] == "ハイキャッツ" and res["checked"][0]["after"] == "やあ、ねこたち"


def test_our_text_never_covers_the_middle_of_the_picture():
    """Owner 2026-12-16: a caption over the cat's face, a translation of centred text placed right next to it."""
    kinds = ["narration", "inner_voice", "emphasis", "reaction"]
    captions = [{"start": 2 * i, "end": 2 * i + 1.5, "text": "残高がマイナスみたい", "kind": k, "speaker": "猫"}
                for i, k in enumerate(kinds)]  # fmt: skip
    cues = [{"start": 9, "end": 10, "text": "長い台詞の一行目がここ\n二行目もここにある", "speaker": "人"},
            {"start": 11, "end": 12, "text": "中央より上の訳", "source_y": 0.45},
            {"start": 13, "end": 14, "text": "中央より下の訳", "source_y": 0.6}]  # fmt: skip
    for layout in (Layout(), BANDS):
        ass = build_ass(cues, "ja", 15, layout=layout, captions=captions, text_fx="slide")
        assert centred_texts(ass, layout) == []
        middle = sum(centre_zone(layout)) / 2
        ys = [int(m[1]) for m in re.finditer(r"\\move\(540,\d+,540,(\d+)", ass)]
        assert ys and all(abs(y - middle) > 250 for y in ys)
    ass = build_ass(cues[1:], "ja", 15, layout=BANDS)
    (up, _), (down, _) = events(ass, "Dialogue")
    assert up < 598 and down > 1324  # each translation goes to the edge nearest its source
    moved = ass.replace(f"\\pos(540,{up})", "\\pos(540,960)")
    assert centred_texts(moved, BANDS) == ["Dialogue at 0:00:11.00"]


# --- print in another language than the speech (lss.subs.print_language) ---------------------------------------------


class Recorder:
    name = "recorder"

    def __init__(self):
        self.calls = []

    def translate(self, units, target, rules):
        self.calls.append(list(units))
        return [f"訳{n}番" for n, _ in enumerate(units)]


def printed(n, text, start, end, top, kind="subtitle"):
    return {**block(text, top, top + 0.05, start, end, kind), "id": n, "frames": [
        {"t": start, "box": [0.2, top, 0.8, top + 0.05]}]}  # fmt: skip


def italian_job(tmp_path, blocks, **files):
    """Reel 03: Italian speech in two voices with word times, English print without a stated language; the speech
    from 10 to 12 s has no print."""
    said = [("Buongiorno signora", 1.4, 2.3, "S1"), ("ci siamo già visti", 3.0, 6.0, "S2"),
            ("col gatto", 6.0, 8.0, "S1"), ("come ti chiami", 8.0, 9.5, "S2"),
            ("solo detto", 10.0, 12.0, "S1")]  # fmt: skip
    words, sentences = [], []
    for n, (text, a, b, voice) in enumerate(said):
        parts = text.split()
        first = len(words)
        step = (b - a) / len(parts)
        words += [{"word": f" {w}", "start": a + step * k, "end": a + step * (k + 1)} for k, w in enumerate(parts)]
        sentences.append({"id": n, "words": [first, len(words)], "language": "it", "voice": voice})
    speech = {"language": "it", "duration_sec": 20, "words": words, "sentences": sentences, "cues": []}
    return job(tmp_path, speech, **{"ocr/ocr": {"blocks": blocks}}, **files)


REEL_03 = [
    printed(1, "good morning", 1.433, 2.333, 0.70),
    printed(2, "ma'am", 1.433, 2.333, 0.76),
    printed(3, "we already met", 3.0, 4.5, 0.70),
    printed(4, "with the cat", 6.0, 7.5, 0.70),
    printed(5, "what's your name?", 8.0, 9.0, 0.70),
    printed(6, "Anna Maria", 12.5, 13.0, 0.70),
    printed(7, "POV: the neighbour from upstairs", 13.0, 19.0, 0.10, kind="title"),
    printed(8, "BAR ROMA", 14.0, 15.0, 0.40, kind="scene"),
    printed(9, "*with a sigh*", 15.0, 16.0, 0.50),
    printed(10, "Anna Maria", 16.0, 19.0, 0.70),  # exactly 3 s
]


def no_chat(*args, **kwargs):
    raise AssertionError("print mode restores nothing")


def test_print_in_another_language_replaces_the_speech(tmp_path):
    stale = {"version": 3, "status": "ok", "rows": [{"id": 0, "text": "stale"}], "input_hash": "x"}
    d = italian_job(tmp_path, REEL_03, **{"subs/restore": stale})
    fake = Recorder()
    res = run_subs(d, "ja", translator=fake, chat=no_chat)

    assert len(fake.calls) == 1
    units = fake.calls[0]
    assert [(u.text, u.start, u.end) for u in units] == [
        ("good morning ma'am", 1.433, 2.333),
        ("we already met", 3.0, 4.5),
        ("with the cat", 6.0, 7.5),
        ("what's your name?", 8.0, 9.0),
        ("Anna Maria", 12.5, 13.0),
        ("POV: the neighbour from upstairs", 13.0, 19.0),
        ("Anna Maria", 16.0, 19.0),
    ]
    assert {(u.lang, u.kind, u.voice, u.context) for u in units[:5]} == {("en", "caption", None, None)}
    assert res["cues"] == res["placements"] == res["matched_blocks"] == []
    assert res["source_lang"] == "it" and (d / "subs/subs.srt").read_text() == ""
    saved = json.loads((d / "subs/restore.json").read_text(encoding="utf-8"))
    assert saved == res["restore"]
    assert saved["status"] == "none" and saved["rows"] == []
    assert saved["print_decision"] == res["print_decision"] == {
        "lang": "en", "speech_lang": "it", "basis": "subtitles", "votes": {"en": 3}, "markers": 5}  # fmt: skip

    shown = overlay_texts(res["burned_in"], "ja", 20)
    assert [(c["start"], c["end"]) for c in shown] == [(u.start, u.end) for u in units]
    assert not any({"voice", "speaker", "color"} & set(c) for c in shown)
    first = shown[0]["boxes"][0]
    assert first[:3] == (1.433, 2.333, [0.2, 0.7, 0.8, 0.81]) and len(first[3]) == 2
    by_id = {e["id"]: e for e in res["burned_in"]}
    assert [r["source_text"] for r in by_id[1]["rows"]] == ["good morning", "ma'am"]
    assert [p["text"] for p in by_id[1]["provenance"]] == ["good morning", "ma'am"]
    assert by_id[8]["action"] == by_id[9]["action"] == "keep"  # scene text and notes: rule d
    runs = {r["selected_text"]: r["eligible"] for r in saved["print_runs"]}
    assert runs["Anna Maria"] and not runs["BAR ROMA"] and not runs["*with a sigh*"]


def test_short_printed_lines_survive_the_schedule(tmp_path):
    long = "POV: the neighbour from upstairs"
    blocks = [
        *REEL_03[:3],
        printed(4, "with the cat", 6.0, 6.5, 0.70),
        printed(5, "yes?", 8.0, 8.4, 0.70),
        printed(6, "what's your name?", 9.0, 10.0, 0.70),
        printed(7, long, 13.0, 13.6, 0.10, kind="title"),
    ]
    fake = Recorder()
    said = [
        "おはようございます",
        "もう会ったね",
        "猫と一緒に",
        "はい？",
        "お名前は？",
        "上の階のお隣さんがある日突然うちにやって来たときの私の反応がこちらです",
    ]
    fake.translate = lambda units, target, rules: said[: len(units)]
    res = run_subs(italian_job(tmp_path, blocks), "ja", translator=fake, chat=no_chat)
    assert res["print_decision"]["lang"] == "en"
    shown = overlay_texts(res["burned_in"], "ja", 20)
    speech, _, report = schedule([], shown, [], "ja", 20)

    assert report["left_out"] == []
    times = {c["text"]: (c["start"], c["end"]) for c in speech}
    assert times["猫と一緒に"] == (6.0, 6.5) and times["はい？"] == (8.0, 8.4)
    title = [c for c in speech if c["source_text"] == long]
    assert len(title) > 1 and (title[0]["start"], title[-1]["end"]) == (13.0, 13.6)
    assert all(len(x) <= rules_for("ja").max_chars for c in title for x in c["text"].split("\n"))


def test_print_already_in_the_target_language_is_only_blurred(tmp_path, monkeypatch):
    monkeypatch.delenv("LSS_LLM_TEXT_URL", raising=False)
    res = run_subs(italian_job(tmp_path, REEL_03[:5]), "en", chat=no_chat)
    assert res["backend"] == "none" and res["cues"] == []
    assert {e["action"] for e in res["burned_in"]} == {"keep"}
    assert res["print_decision"]["lang"] == "en"


def test_print_in_a_script_the_viewer_reads_is_still_translated_by_its_language(tmp_path):
    italian = ["io che sono qui", "anche questo gatto", "siamo nella stanza"]
    blocks = [printed(n, t, 3.0 + 2 * n, 4.0 + 2 * n, 0.7) for n, t in enumerate(italian)]
    d = italian_job(tmp_path, blocks)
    data = json.loads((d / "asr/transcript.json").read_text(encoding="utf-8"))
    for s in data["sentences"]:
        s["language"] = "fr"
    job(tmp_path, data)
    fake = Recorder()
    fake.translate = lambda units, target, rules: [f"line {n}" for n, _ in enumerate(units)]
    res = run_subs(d, "en", translator=fake, chat=no_chat)
    assert [c["text"] for c in overlay_texts(res["burned_in"], "en", 20)] == ["line 0", "line 1", "line 2"]


def test_title_alone_switches_and_is_translated_however_short(tmp_path):
    title = printed(1, "what you have when we are this", 0.0, 3.0, 0.10, kind="title")
    d = italian_job(tmp_path, [title])
    data = json.loads((d / "asr/transcript.json").read_text(encoding="utf-8"))
    data["duration_sec"] = 4
    job(tmp_path, data)
    fake = Recorder()
    res = run_subs(d, "ja", translator=fake, chat=no_chat)
    assert res["print_decision"]["basis"] == "title"
    assert [(u.start, u.end) for u in fake.calls[0]] == [(0.0, 3.0)]
    assert [(c["start"], c["end"]) for c in overlay_texts(res["burned_in"], "ja", 4)] == [(0.0, 3.0)]


def test_noisy_captions_in_the_speech_language_keep_the_normal_path(tmp_path, monkeypatch):
    """The expected values are those of the code before the print path existed."""
    monkeypatch.delenv("LSS_LLM_TEXT_URL", raising=False)
    said = [("we already met", 3.0, 6.0), ("with the cat", 6.0, 8.0), ("what is your name", 8.0, 9.5)]
    words, sentences = [], []
    for n, (text, a, b) in enumerate(said):
        parts, first = text.split(), len(words)
        step = (b - a) / len(parts)
        words += [{"word": f" {w}", "start": a + step * k, "end": a + step * (k + 1)} for k, w in enumerate(parts)]
        sentences.append({"id": n, "words": [first, len(words)], "language": "en", "voice": "S1"})
    speech = {"language": "en", "duration_sec": 20, "words": words, "sentences": sentences, "cues": []}
    blocks = [
        printed(1, "we alreaby met", 3.0, 6.0, 0.70),
        printed(2, "with the cat!", 6.0, 8.0, 0.70),
        printed(3, "Buona sera", 12.5, 13.0, 0.70),
        printed(4, "BAR ROMA", 14.0, 15.0, 0.40, kind="scene"),
        printed(5, "an old friend of mine", 13.0, 19.0, 0.10, kind="title"),
    ]
    fake = Recorder()
    res = run_subs(job(tmp_path, speech, **{"ocr/ocr": {"blocks": blocks}}), "ja", translator=fake)
    assert "print_decision" not in res
    assert not any("fixed" in c for c in overlay_texts(res["burned_in"], "ja", 20))
    assert [(u.text, u.start, u.end, u.kind) for u in fake.calls[0]] == [
        ("we already met", 3.0, 6.0, "matched_speech"),
        ("with the cat", 6.0, 8.0, "matched_speech"),
        ("what is your name", 8.0, 9.5, "speech"),
        ("an old friend of mine", 13.0, 19.0, "caption"),
    ]
    assert [(p["printed"], p["case"]) for p in res["placements"]] == [
        ("we alreaby met", "b"),
        ("with the cat!", "b"),
        ("", "c"),
    ]
    assert [(c["text"], c["start"], c["end"]) for c in res["cues"]] == [
        ("訳0番", 3.0, 6.0),
        ("訳1番", 6.0, 8.0),
        ("訳2番", 8.0, 9.5),
    ]
    assert [p["anchor_uv"] for p in res["placements"]] == [[0.5, 0.725]] * 3
    assert [(e["id"], e["action"], e.get("reason")) for e in res["burned_in"]] == [
        (1, "keep", "speech"),
        (2, "keep", "speech"),
        (3, "keep", "unpaired_too_short"),  # rule d: shown 3 s or less
        (4, "keep", "unpaired_too_short"),
        (5, "translate", None),
    ]
