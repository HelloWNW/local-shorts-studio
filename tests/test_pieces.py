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


def test_multiple_printed_captions_without_a_source_pause_stay_one_source_piece():
    """Printed boundaries belong to ownership, not to source speech splitting."""
    from types import SimpleNamespace

    s = sentence("one two three", step=1.0)
    claims = {
        0: [
            SimpleNamespace(start=0.0, end=0.9, view=SimpleNamespace(box=(0, 0, 1, 1))),
            SimpleNamespace(start=1.0, end=2.0, view=SimpleNamespace(box=(0, 0, 1, 1))),
        ]
    }
    pieces, rows, assigned = cut_all([s], {0: Row(0, s.text, s.text)}, claims)
    assert len(pieces) == 1
    assert rows[pieces[0].id].text == s.text
    assert assigned[pieces[0].id] == claims[0]


def test_a_long_sentence_is_cut_at_clause_punctuation_with_its_own_voice_time():
    text = "Yo, I'm driving, and a hawk, a fucking hawk, hits my car, shits, shits as it hits my car, and it drops it"
    s = sentence(text)
    pieces, rows, _ = cut_all([s], {0: Row(0, text, text)})
    assert len(pieces) >= 2 and all(p.parent == 0 for p in pieces)
    assert " ".join(r.text for r in rows.values()).split() == text.split()  # nothing lost, nothing added
    assert all(a.end <= b.start + 1e-9 for a, b in zip(pieces, pieces[1:], strict=False))
    assert pieces[0].start == s.start and pieces[-1].end == s.end


def test_a_second_speaker_after_a_split_keeps_its_own_voice_by_parent_id():
    text = "Yo, I'm driving, and a hawk, a fucking hawk, hits my car, shits, shits as it hits my car, and it drops it"
    ws = words(text)
    first = Sentence(0, ws[0]["start"], ws[-1]["end"], text, "en", "S1", ws)
    ws2 = words("No way", start=ws[-1]["end"] + 1.0)
    second = Sentence(1, ws2[0]["start"], ws2[-1]["end"], "No way", "en", "S2", ws2)
    sents = [first, second]
    pieces, _, _ = cut_all(sents, {s.id: Row(s.id, s.text, s.text) for s in sents})
    assert len([p for p in pieces if p.parent == 0]) >= 2
    voices = {s.id: s.voice for s in sents}
    assert all(p.voice == voices[p.parent] for p in pieces)
    assert [p.voice for p in pieces if p.parent == 1] == ["S2"]
    assert [p.voice for p in pieces][-1] == "S2" and len({p.id for p in pieces}) == len(pieces)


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
    by_sentence = {}
    for record in records:
        by_sentence.setdefault(record["parent_id"], []).append(record["word_span"])
    for sentence_spans in by_sentence.values():
        assert sentence_spans[0][0] == 0
        assert all(a[1] == b[0] for a, b in zip(sentence_spans, sentence_spans[1:], strict=False))
        assert sentence_spans[-1][1] > sentence_spans[0][0]
    matched = {r["id"] for r in result["matched_blocks"]}
    claimed = {member for record in records for member in record["members"]}
    assert matched <= claimed
    if sample == "03":
        assert len(records) == 3
        assert any("," in u.text or "?" in u.text for u in seen if u.kind == "matched_speech")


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
    # The shared print claim does not define source-piece timing.
    assert all(p.parent in (0, 1, 2) for p in pieces)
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
    assert len(pieces) == 1 and not pieces[0].estimated
    assert rows[pieces[0].id].text == s.text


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
    assert [rows[p.id].text for p in pieces] == [s.text]
    assert sum(len(p.words) for p in pieces) == 1
