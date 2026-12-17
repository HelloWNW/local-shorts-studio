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
    pieces, rows = cut_all([s], {0: Row(0, s.text, s.text)})
    assert len(pieces) == 1 and rows[0].text == s.text and pieces[0].parent == 0


def test_a_long_sentence_is_cut_at_clause_punctuation_with_its_own_voice_time():
    text = "Yo, I'm driving, and a hawk, a fucking hawk, hits my car, shits, shits as it hits my car, and it drops it"
    s = sentence(text)
    pieces, rows = cut_all([s], {0: Row(0, text, text)})
    assert len(pieces) >= 2 and all(p.parent == 0 for p in pieces)
    assert " ".join(r.text for r in rows.values()).split() == text.split()  # nothing lost, nothing added
    assert all(a.end <= b.start + 1e-9 for a, b in zip(pieces, pieces[1:], strict=False))
    assert pieces[0].start == s.start and pieces[-1].end == s.end


def test_the_restored_words_are_cut_not_the_heard_ones():
    heard = "I know I wrote his name in my death note, but now he is alive and snuffing his face, what is going on here"
    restored = heard.replace("snuffing", "stuffing")
    s = sentence(heard)
    pieces, rows = cut_all([s], {0: Row(0, restored, heard)})
    assert any("stuffing" in r.text for r in rows.values()) and not any("snuffing" in r.text for r in rows.values())
    assert any("snuffing" in p.text for p in pieces)  # the heard words keep the times and the pairing


@pytest.mark.skipif(not os.environ.get("LSS_BLUR_CHECK_DIR"), reason="sample data not available")
def test_sample_03_gives_three_pieces_like_the_old_cues():
    root = Path(os.environ["LSS_BLUR_CHECK_DIR"]).parent / "output" / "2026-12-17-speakers"
    t = json.loads(next(root.glob("03-*.transcript.json")).read_text())
    sents = sentences_in_clip(t, 0.0, float(t["duration_sec"]))
    pieces, _ = cut_all(sents, {s.id: Row(s.id, s.text, s.text) for s in sents})
    assert len(sents) == 1 and len(pieces) == 3
