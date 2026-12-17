"""A restored sentence is cut into display pieces like the old ASR cues, each piece placed on its own."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from lss.subs.pieces import cut_all
from lss.subs.restore import Row, Sentence, sentences_in_clip


def words(text: str, step: float = 0.3, gaps: dict[int, float] | None = None, start: float = 0.0):
    out, t = [], start
    for n, w in enumerate(text.split()):
        t += (gaps or {}).get(n, 0.0)
        out.append({"word": (" " if n else "") + w, "start": round(t, 3), "end": round(t + step - 0.05, 3)})
        t += step
    return out


def sentence(text: str, **kw) -> Sentence:
    ws = words(text, **kw)
    return Sentence(0, ws[0]["start"], ws[-1]["end"], text, "en", "S1", ws)


def test_a_short_sentence_stays_one_piece_with_the_same_text():
    s = sentence("Does height matter in a man?")
    pieces, rows, _ = cut_all([s], {0: Row(0, s.text, s.text)})
    assert len(pieces) == 1 and rows[0].text == s.text and pieces[0].parent == 0


def test_a_long_sentence_is_cut_at_clause_punctuation_with_its_own_voice_time():
    text = "Yo, I'm driving, and a hawk, a fucking hawk, hits my car, shits, shits as it hits my car, and it drops it"
    s = sentence(text)
    pieces, rows, _ = cut_all([s], {0: Row(0, text, text)})
    assert len(pieces) >= 2 and all(p.parent == 0 for p in pieces)
    assert " ".join(r.text for r in rows.values()).split() == text.split()  # nothing lost, nothing added
    assert all(a.end <= b.start + 1e-9 for a, b in zip(pieces, pieces[1:], strict=False))
    assert pieces[0].start == s.start and pieces[-1].end == s.end


def test_the_restored_words_are_cut_not_the_heard_ones():
    heard = "I know I wrote his name in my death note, but now he is alive and snuffing his face, what is going on here"
    restored = heard.replace("snuffing", "stuffing")
    s = sentence(heard)
    pieces, rows, _ = cut_all([s], {0: Row(0, restored, heard)})
    assert any("stuffing" in r.text for r in rows.values()) and not any("snuffing" in r.text for r in rows.values())
    assert any("snuffing" in p.text for p in pieces)  # the heard words keep the times and the pairing


@pytest.mark.skipif(not os.environ.get("LSS_BLUR_CHECK_DIR"), reason="sample data not available")
def test_sample_03_gives_three_pieces_like_the_old_cues():
    root = Path(os.environ["LSS_BLUR_CHECK_DIR"]).parent / "output" / "2026-12-17-speakers"
    t = json.loads(next(root.glob("03-*.transcript.json")).read_text())
    sents = sentences_in_clip(t, 0.0, float(t["duration_sec"]))
    pieces, _, _ = cut_all(sents, {s.id: Row(s.id, s.text, s.text) for s in sents})
    assert len(sents) == 1 and len(pieces) == 3


@pytest.mark.parametrize("sample", ["03", "19"])
def test_sample_owned_blocks_survive_through_subs_stage(sample, tmp_path, monkeypatch):
    if not os.environ.get("LSS_BLUR_CHECK_DIR"):
        pytest.skip("sample data not available")
    from lss.subs import stage
    from lss.subs.restore import Restored

    root = Path(os.environ["LSS_BLUR_CHECK_DIR"])
    transcript_path = next((root.parent / "output" / "2026-12-17-speakers").glob(f"{sample}-*.transcript.json"))
    transcript = json.loads(transcript_path.read_text())
    ocr = json.loads((root / sample / "ocr.json").read_text())
    seen = []

    class Translator:
        name = "fake"

        def translate(self, units, target, rules):
            seen.extend(units)
            return ["これは翻訳です" for _ in units]

    def restored(sents, claims, chat, **kwargs):
        return Restored({s.id: Row(s.id, s.text, s.text, status="heard") for s in sents}, "ok")

    monkeypatch.setattr(stage, "restore", restored)
    result = stage._run_restored(
        tmp_path,
        "ja",
        None,
        object(),
        Translator(),
        "standard",
        "auto",
        0,
        transcript,
        (0, transcript["duration_sec"]),
        ocr,
    )
    records = result["placements"]
    assert all(c["locked"] and c["placement"] for c in result["cues"])
    assert len(result["cues"]) == len(records)
    assert all(u.context for u in seen if u.kind == "matched_speech")
    if sample == "03":
        assert [r["word_span"] for r in records] == [[0, 12], [12, 13], [13, 24], [24, 28], [28, 31]]
        assert [r["members"] for r in records] == [[1, 2], [3], [4, 5, 6], [7], [8]]
        assert [r["voice_interval"] for r in records] == [
            [0.0, 6.96],
            [7.74, 8.3],
            [8.78, 12.86],
            [12.86, 15.24],
            [16.24, 17.44],
        ]
        assert [u.text for u in seen if u.kind == "matched_speech"][1:3] == [
            "shits,",
            "shits as it hits my car, and it drops this fucking",
        ]
        assert [u.text for u in seen if u.kind == "caption"] == [ocr["blocks"][0]["text"]]
        assert {r["id"] for r in result["matched_blocks"]} == {1, 3, 4, 7, 8}
    else:
        from fractions import Fraction

        from lss.render.ffmpeg import Media
        from lss.subs.ass import Layout
        from lss.subs.overlay import plan_blur

        assert len(records) == 20
        assert {m for r in records for m in r["members"]}.isdisjoint({3, 4, 5})
        assert all(result["burned_in"][i]["reason"] == "unpaired_too_short" for i in (3, 4, 5))
        assert records[2]["source_text"] == "matter in a man?"
        assert not [u for u in seen if u.kind == "caption"]
        blur = plan_blur(ocr, result, Media(transcript["duration_sec"], Fraction(60), False, 1080, 1920), Layout())
        assert {3, 4, 5} <= {line["id"] for line in blur.lines}


def test_shared_caption_three_speakers_keep_distinct_text_and_voice_clocks():
    from lss.subs.burned import plan
    from lss.subs.place import group_captions
    from lss.subs.restore import pair, views_of

    sents = [
        Sentence(0, 0.0, 2.5, "Hello", "en", "S1", [{"word": "Hello", "start": 0, "end": 2.5}]),
        Sentence(1, 0.5, 2.5, "Goodbye", "en", "S2", [{"word": "Goodbye", "start": 0.5, "end": 2.5}]),
        Sentence(2, 0.8, 2.5, "Thanks", "en", "S3", [{"word": "Thanks", "start": 0.8, "end": 2.5}]),
    ]
    block = {
        "id": 8,
        "text": "Hello Goodbye Thanks",
        "kind": "subtitle",
        "start": 0,
        "end": 3,
        "box": [0.2, 0.5, 0.8, 0.6],
        "lines": 1,
        "script": "Latn",
    }
    claims = pair(sents, views_of(group_captions(plan({"blocks": [block]}, "", "en"))))
    pieces, rows, assigned = cut_all(sents, {s.id: Row(s.id, s.text, s.text) for s in sents}, claims)
    assert [rows[p.id].text for p in pieces] == ["Hello", "Goodbye", "Thanks"]
    assert [(p.start, p.end) for p in pieces] == [(0, 2.5), (0.5, 2.5), (0.8, 2.5)]
    assert all(assigned[p.id][0].case14 and assigned[p.id][0].view.ids == [8] for p in pieces)


def test_corrected_and_repeated_words_are_conserved_across_printed_pieces():
    from lss.subs.burned import plan
    from lss.subs.place import group_captions
    from lss.subs.restore import pair, views_of

    s = sentence("shits shits snuffing face")
    blocks = [
        {
            "id": i,
            "text": text,
            "start": a,
            "end": b,
            "kind": "subtitle",
            "box": [0.2, 0.5, 0.8, 0.6],
            "lines": 1,
            "script": "Latn",
        }
        for i, (text, a, b) in enumerate([("shits", 0, 0.27), ("shits", 0.3, 0.57), ("stuffing face", 0.6, 1.2)])
    ]
    claims = pair([s], views_of(group_captions(plan({"blocks": blocks}, "", "en"))))
    # The correction is grounded by the parent restore, regardless of its own local alignment.
    restored = "shits shits stuffing face"
    pieces, rows, assigned = cut_all([s], {0: Row(0, restored, s.text)}, claims)
    assert " ".join(rows[p.id].text for p in pieces) == restored
    assert [w["word"].strip() for p in pieces for w in p.words] == ["shits", "shits", "snuffing", "face"]
    assert sum(len(c) for c in assigned.values()) == len(claims[0])


def test_untimed_print_cuts_keep_all_restored_text():
    from lss.subs.burned import plan
    from lss.subs.place import group_captions
    from lss.subs.restore import pair, views_of

    s = Sentence(0, 0, 4, "hello there goodbye friend", "en", "S1")
    blocks = [
        {
            "id": i,
            "text": text,
            "start": a,
            "end": b,
            "kind": "subtitle",
            "box": [0.2, 0.5, 0.8, 0.6],
            "lines": 1,
            "script": "Latn",
        }
        for i, (text, a, b) in enumerate([("hello there", 0, 2), ("goodbye friend", 2, 4)])
    ]
    claims = pair([s], views_of(group_captions(plan({"blocks": blocks}, "", "en"))))
    pieces, rows, _ = cut_all([s], {0: Row(0, s.text, s.text)}, claims)
    assert len(pieces) == 2 and all(p.estimated for p in pieces)
    assert " ".join(rows[p.id].text for p in pieces) == s.text


def test_unspaced_captions_can_split_inside_one_heard_word():
    from lss.subs.burned import plan
    from lss.subs.place import group_captions
    from lss.subs.restore import pair, views_of

    s = Sentence(0, 0, 2, "こんにちはありがとう", "ja", "S1", [{"word": "こんにちはありがとう", "start": 0, "end": 2}])
    blocks = [
        {
            "id": i,
            "text": text,
            "start": a,
            "end": b,
            "kind": "subtitle",
            "box": [0.2, 0.5, 0.8, 0.6],
            "lines": 1,
            "script": "Jpan",
        }
        for i, (text, a, b) in enumerate([("こんにちは", 0, 1), ("ありがとう", 1, 2)])
    ]
    claims = pair([s], views_of(group_captions(plan({"blocks": blocks}, "", "ja"))))
    pieces, rows, _ = cut_all([s], {0: Row(0, s.text, s.text)}, claims)
    assert [rows[p.id].text for p in pieces] == ["こんにちは", "ありがとう"]
    assert sum(len(p.words) for p in pieces) == 1
    assert [(p.start, p.end) for p in pieces] == [(0, 1), (1, 2)]
