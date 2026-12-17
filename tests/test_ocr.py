"""ocr stage: text lines per frame -> timed blocks, the reading cache, ocr.json; the real models on synthetic video."""

import importlib.util
import json
import re
import shutil
import subprocess

import pytest

from lss.ocr import stage
from lss.ocr.change import Template
from lss.ocr.engine import Reading
from lss.ocr.track import Line, best_text, blocks, join_lines, kind_of, rows, same_text
from lss.subs.ass import Layout, build_ass
from lss.subs.burned import match_speech, overlay_texts, plan, speech_matches, translated, zones
from lss.subs.cues import Unit

STEP = 0.2


def frames(*shown, until=6.0):
    """Frames every STEP s; `shown` = (start, end, lines) where lines = [(box, text)]."""
    out = []
    for i in range(round(until / STEP)):
        t = round(i * STEP, 3)
        out.append((t, [Line(box, text, 0.95) for a, b, items in shown if a <= t < b for box, text in items]))
    return out


SUB = (0.2, 0.70, 0.8, 0.74)
SUB2 = (0.25, 0.745, 0.75, 0.785)


def test_every_line_has_its_own_box():
    got = rows([Line(SUB2, "with my cat", 0.9), Line(SUB, "first time unboxing", 0.8)])
    assert [(line.text, line.box) for line, _ in got] == [("first time unboxing", SUB), ("with my cat", SUB2)]
    found = blocks(frames((0.0, 2.0, [(SUB, "first time unboxing"), (SUB2, "with my cat")])), STEP, 6.0)
    assert [(b["id"], b["text"], b["lines"], b["box"]) for b in found] == [
        (0, "first time unboxing", 1, list(SUB)),
        (1, "with my cat", 1, list(SUB2)),
    ]
    assert join_lines(["猫が", "来た"]) == "猫が来た" and join_lines(["a", "猫"]) == "a 猫"
    # a piece of a line found twice by the detector is not a second line
    ((only, _),) = rows([Line(SUB, "they'll be talking", 0.9), Line((0.5, 0.705, 0.7, 0.735), "talk", 0.9)])
    assert only.text == "they'll be talking"
    # a line the detector cut in two: apart, or overlapping (as found in a real reel at 540 x 960)
    cut = [Line((0.178, 0.359, 0.396, 0.407), "*noises o", 0.9), Line((0.465, 0.371, 0.694, 0.4), "ure adorat", 0.8)]
    ((one, pieces),) = rows(cut)
    assert one.text == "*noises o ure adorat" and one.box == (0.178, 0.359, 0.694, 0.407) and len(pieces) == 2
    cut = [Line((0.178, 0.36, 0.431, 0.406), "*noises of", 0.9), Line((0.415, 0.365, 0.813, 0.406), "f pure", 0.9)]
    assert len(rows(cut)) == 1
    far = [Line((0.05, 0.36, 0.3, 0.4), "left", 0.9), Line((0.7, 0.36, 0.95, 0.4), "right", 0.9)]
    assert len(rows(far)) == 2  # two texts on one level


def test_a_subtitle_gets_its_exact_time_and_box():
    found = blocks(frames((1.0, 3.0, [(SUB, "hello there")]), (3.0, 4.6, [(SUB, "goodbye now")])), STEP, 6.0)
    assert [(b["text"], b["start"], b["end"], b["kind"]) for b in found] == [
        ("hello there", 1.0, 3.0, "subtitle"),
        ("goodbye now", 3.0, 4.6, "subtitle"),
    ]  # a new text at the same place is a new block
    assert found[0]["box"] == list(SUB) and len(found[0]["frames"]) == 10
    assert found[0]["lang"] is None and found[0]["script"] == "Latn"


def test_a_caption_shown_word_by_word_is_one_block_with_all_its_words():
    words = ["they'll", "they'll be talking", "they'll be talking about this"]
    shown = [(1.0 + 0.4 * i, 1.4 + 0.4 * i, [((0.2, 0.7, 0.3 + 0.2 * i, 0.74), w)]) for i, w in enumerate(words)]
    shown.append((2.2, 3.0, [((0.2, 0.7, 0.7, 0.74), words[-1])]))
    (b,) = blocks(frames(*shown), STEP, 6.0)
    assert b["text"] == "they'll be talking about this" and (b["start"], b["end"]) == (1.0, 3.0)


def test_a_title_wiped_off_line_by_line_stays_one_block():
    title = [(SUB, "first time unboxing"), (SUB2, "antimatter with my cat")]
    wiped = [((0.2, 0.70, 0.35, 0.74), "firs"), ((0.25, 0.745, 0.4, 0.785), "antima")]
    top, bottom = blocks(frames((0.0, 4.0, title), (4.0, 4.6, wiped)), STEP, 6.0)
    assert (top["text"], bottom["text"]) == ("first time unboxing", "antimatter with my cat")
    assert top["start"] == bottom["start"] == 0.0 and top["end"] >= 4.0 and bottom["end"] >= 4.0


def test_a_list_written_line_by_line_has_a_block_per_line():
    """Twingo (review 2026-12-16): the translation named the last item seconds before it was written."""
    head, bmw, twingo = (
        ((0.2, 0.27, 0.78, 0.31), "Christmas List:"),
        ((0.25, 0.32, 0.5, 0.36), "BMW"),
        ((0.25, 0.37, 0.55, 0.41), "Twingo"),
    )
    shown = [(0.0, 2.0, [head, bmw]), (2.0, 6.0, [head, bmw, twingo])]
    got = [(b["text"], b["start"]) for b in blocks(frames(*shown), STEP, 6.0)]
    assert got == [("Christmas List:", 0.0), ("BMW", 0.0), ("Twingo", 2.0)]


def test_misreadings_and_gaps():
    shown = [(0.0, 1.0, [(SUB, "making friends in Türkiye")]), (1.0, 1.6, [(SUB, "makingfriendsin Türkiye")]),
             (1.8, 3.0, [(SUB, "making friends in Türkiye")])]  # fmt: skip
    (b,) = blocks(frames(*shown), STEP, 6.0)  # a missed frame or two and a bad reading change nothing
    assert b["text"] == "making friends in Türkiye" and (b["start"], b["end"]) == (0.0, 3.0)
    assert blocks(frames((1.0, 1.2, [(SUB, "flash")])), STEP, 6.0) == []  # one frame: noise
    assert best_text(["abc", "abcdef", "abc"]) == "abc"  # a longer reading seen once is a misreading
    assert best_text(["a b", "ab", "a b"]) == "a b"
    assert same_text("hey guys", "Hey guys!") and not same_text("hey guys", "so where are you from")


def test_what_is_overlay_text():
    still = [SUB] * 5
    assert kind_of("hello there", still, 0.0, 2.0, 12.0) == "subtitle"
    assert kind_of("POV: making friends", still, 0.0, 11.0, 12.0) == "title"
    assert kind_of("tiny print", [(0.4, 0.5, 0.6, 0.51)] * 3, 0.0, 2.0, 12.0) == "scene"
    assert kind_of("@someone", [(0.03, 0.9, 0.3, 0.94)] * 3, 0.0, 2.0, 12.0) == "scene"  # off to the side
    assert kind_of("寺", [(0.5, 0.4, 0.7, 0.45)] * 3, 0.0, 2.0, 12.0) == "subtitle"  # one rule: no letter count
    assert kind_of("cut off sign", [(0.3, 0.95, 0.7, 0.999)] * 3, 0.0, 2.0, 12.0) == "scene"  # at the edge


FPS = 30
WORDS = ("running", "finger", "does", "hello", "run")


def _glyphs(word):
    """A pattern of black and white 4 px squares, its own for every word: what the pixel tests see as text."""
    np = pytest.importorskip("numpy")
    cells = np.random.default_rng(WORDS.index(word)).integers(0, 2, (6, 30)) * 255
    return np.repeat(np.repeat(cells, 4, 0), 4, 1).astype(np.uint8)


def _video(*shown, seconds, fps=FPS):
    """(t, frame) over a background that changes in every frame: `shown` = (first frame, last + 1, word, x, y, dx) with
    dx px of movement per frame."""
    np = pytest.importorskip("numpy")
    for i in range(round(seconds * fps)):
        ramp = (np.arange(270) // 3 + 11 * i) % 80 + 90  # never black or white, no strong edges but its wrap
        frame = np.repeat(np.repeat(ramp[None, :], 480, 0)[..., None], 3, 2).astype(np.uint8)
        for a, b, word, x, y, dx in shown:
            if a <= i < b:
                left = x + dx * (i - a)
                frame[y : y + 24, left : left + 120] = _glyphs(word)[..., None]
        yield i / fps, frame


class FakeReader:
    """Finds the glyph patterns in a frame and reads which word one is; counts both."""

    def __init__(self, score=0.9):
        self.detections, self.reads, self.score = 0, 0, score

    def detect(self, frame):
        np = pytest.importorskip("numpy")
        self.detections += 1
        ink = (frame[..., 0] == 0) | (frame[..., 0] == 255)
        rows = np.flatnonzero(ink.sum(1) > 40)
        out = []
        for run in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
            if len(run):
                cols = np.flatnonzero(ink[run[0] : run[-1] + 1].any(0))
                out.append((int(cols[0]), int(run[0]), int(cols[-1]) + 1, int(run[-1]) + 1))
        return out

    def read(self, crop):
        np = pytest.importorskip("numpy")
        self.reads += 1
        inked = (crop[..., 0] == 0) | (crop[..., 0] == 255)
        ys, xs = np.flatnonzero(inked.sum(1) > 40), np.flatnonzero(inked.sum(0) > 4)
        got = crop[ys[0] : ys[0] + 24, xs[0] : xs[0] + 120, 0]
        for word in WORDS:
            want = _glyphs(word)
            if got.shape == want.shape and (got == want).mean() > 0.95:
                return Reading(word, self.score)
        return Reading("", 0.0)


def _blocks(*shown, seconds, fps=FPS, reader=None):
    pytest.importorskip("numpy")
    reader = reader or FakeReader()
    seen, stats = stage.read_frames(_video(*shown, seconds=seconds, fps=fps), reader, fps)
    return blocks(seen, 1 / fps, seconds, 480 / 270, stage.min_still_frames()), stats


def test_a_new_word_in_the_same_box_ends_the_old_one_at_its_frame():
    """ "running" stayed on screen after "*finger*" replaced it in the same place (the box did not move)."""
    found, stats = _blocks((0, 40, "running", 75, 300, 0), (40, 90, "finger", 75, 300, 0), seconds=3.0)
    assert [(b["text"], b["start"], b["end"], b["kind"]) for b in found] == [
        ("running", 0.0, 1.333, "subtitle"),
        ("finger", 1.333, 3.0, "subtitle"),
    ]
    # the moving background alone costs no readings: one per word and one safety reread
    assert stats["recognised"] <= 4 and stats["detections"] <= 12


def test_a_short_word_gets_its_own_frames_and_a_flash_is_dropped():
    # 6 frames of 30 (0.2 s) between two runs of the detector: found, and followed back to where it appeared
    found, _ = _blocks((14, 20, "does", 75, 300, 0), (40, 41, "hello", 75, 100, 0), seconds=2.0)
    assert [(b["text"], b["start"], b["end"]) for b in found] == [("does", 0.467, 0.667)]


def test_text_that_moves_with_the_picture_is_not_stored():
    found, _ = _blocks((0, 60, "hello", 30, 200, 2), seconds=2.0)
    assert found == []
    found, _ = _blocks((0, 60, "hello", 30, 200, 2), (0, 60, "finger", 75, 300, 0), seconds=2.0)
    assert [b["text"] for b in found] == ["finger"]  # the caption beside it stays


def _still(boxes, text="DEATH NOTE", step=1 / 30):
    """blocks() of one line with these boxes in turn, given in px of the 540 x 960 grid."""
    shown = [
        (i * step, [Line((a / 540, b / 960, c / 540, d / 960), text, 0.9, run=1)])
        for i, (a, b, c, d) in enumerate(boxes)
    ]
    return blocks(shown, step, len(boxes) * step, min_frames=5)


BOX = (100, 600, 300, 640)


def _moved(dx=0, dy=0, dw=0, dh=0):
    return (BOX[0] + dx, BOX[1] + dy, BOX[2] + dx + dw, BOX[3] + dy + dh)


def test_the_stillness_tolerance():
    """The centre varies by at most 3 px, width and height by at most 6 px from their median."""
    assert _still([BOX] * 6 + [_moved(dx=3, dy=3)] * 6)
    assert _still([BOX] * 6 + [_moved(dx=4)] * 6) == [] == _still([BOX] * 6 + [_moved(dy=4)] * 6)
    assert _still([BOX] * 8 + [_moved(dx=-3, dw=6)] * 3)
    assert _still([BOX] * 8 + [_moved(dx=-4, dw=8)] * 3) == []  # resized about its centre
    assert _still([BOX] * 8 + [_moved(dy=-4, dh=8)] * 3) == []
    assert _still([_moved(dy=i // 3) for i in range(30)]) == []  # a slow drift
    assert _still([BOX] * 10 + [_moved(dy=9)] * 3 + [BOX] * 10) == []  # shaken and back
    assert _still([BOX] * 40 + [_moved(dx=8)] * 2) == []  # late movement drops the whole appearance


def test_a_part_of_a_line_read_on_its_own_is_not_stored_twice():
    whole = Line((0.2, 0.3, 0.8, 0.36), "Peak Audi Experience", 0.9, run=1)
    part = Line((0.2, 0.3, 0.5, 0.36), "Peak Audi Ex", 0.9, run=2)
    shown = [(i / 30, [whole, part] if 10 <= i < 20 else [whole]) for i in range(40)]
    assert [b["text"] for b in blocks(shown, 1 / 30, 2.0, min_frames=5)] == ["Peak Audi Experience"]


def test_a_quiet_read_of_a_piece_of_a_moving_thing_is_not_stored():
    cover = [(i / 30, [Line((0.3 + i / 200, 0.3, 0.6 + i / 200, 0.36), "XEATZ NTE", 0.9, run=1)]) for i in range(20)]
    piece = [(i / 30, [Line((0.5, 0.42, 0.56, 0.425), "tiny print", 0.9, run=1)]) for i in range(26, 32)]
    assert blocks(cover + piece, 1 / 30, 2.0, min_frames=5) == []
    other = [(t, [Line(x.box, x.text, x.score, run=2) for x in lines]) for t, lines in piece]
    assert [b["text"] for b in blocks(cover + other, 1 / 30, 2.0, min_frames=5)] == ["tiny print"]


def test_rows_and_props_that_overlap():
    def cover(i):
        return Line((0.1, 0.55 + 0.004 * i, 0.9, 0.7 + 0.004 * i), "XEATX NOTE", 0.9, run=1)

    top = Line((0.2, 0.68, 0.8, 0.71), "you can't spell death", 0.9, run=2)
    low = Line((0.3, 0.715, 0.7, 0.745), "without eat.", 0.9, run=3)
    found = blocks([(i / 30, [cover(i), top, low]) for i in range(30)], 1 / 30, 1.0, min_frames=5)
    assert [b["text"] for b in found] == ["you can't spell death", "without eat."]


def test_a_box_around_two_lines_is_split_between_them():
    np = pytest.importorskip("numpy")
    grey = np.full((200, 200), 100, np.uint8)
    for top in (40, 80):
        grey[top : top + 24, 20:180:6] = 250
    assert stage.split_lines(grey, (10, 36, 190, 108)) == [(10, 36, 190, 72), (10, 72, 190, 108)]
    assert stage.split_lines(grey, (10, 36, 190, 68)) == [(10, 36, 190, 68)]


def test_a_translation_box_keeps_off_the_line_next_to_it():
    def block(i, top, text, end=2.0):
        return {"id": i, "start": 0.0, "end": end, "text": text, "kind": "subtitle", "script": "Latn", "lang": None,
                "box": [0.2, top, 0.8, top + 0.04], "frames": []}  # fmt: skip

    entries = plan({"blocks": [block(0, 0.6, "first line here"), block(1, 0.642, "second line here")]}, "ja")
    entries = translated(entries, ["いちぎょうめ", "にぎょうめです"], "ja")
    ass = build_ass(overlay_texts(entries, "ja", 3.0), "ja", 3.0)
    events = [x.split(",", 9) for x in ass.splitlines() if x.startswith("Dialogue") and "Replacement" in x]
    assert sorted({e[4] for e in events}) == ["ocr0", "ocr1"]  # each drawn text says whose it is
    at = {e[4]: tuple(int(v) for v in re.search(r"pos\((\d+),(\d+)\).*\\fs(\d+)", e[9]).groups()) for e in events}
    # Each text is centred on the centre of its own line (1152-1229 and 1233-1309), whatever the size of the line.
    assert at["ocr0"][:2] == (540, 1190) and at["ocr1"][:2] == (540, 1271)
    assert at["ocr0"][1] + at["ocr0"][2] / 2 <= at["ocr1"][1] - at["ocr1"][2] / 2  # and neither reaches over the other
    assert {e[0] for e in events} == {"Dialogue: 1"} and r"\p1" not in ass and r"\clip" not in ass  # no plate


def test_a_line_is_a_part_of_another_only_where_it_is():
    def block(i, top, text):
        return {"id": i, "start": 0.0, "end": 2.0, "text": text, "kind": "subtitle", "script": "Latn", "lang": None,
                "box": [0.2, top, 0.8, top + 0.04], "frames": []}  # fmt: skip

    apart = plan({"blocks": [block(0, 0.6, "eat note"), block(1, 0.7, "an eat note here")]}, "ja")
    assert [e["action"] for e in apart] == ["translate", "translate"]
    over = plan({"blocks": [block(0, 0.6, "eat note"), block(1, 0.6, "an eat note here")]}, "ja")
    assert [e["action"] for e in over] == ["keep", "translate"]


def test_the_stored_box_is_the_text_not_the_detectors_margin():
    class Roomy(FakeReader):
        def detect(self, frame):
            return [(x0 - 12, y0 - 8, x1 + 12, y1 + 8) for x0, y0, x1, y1 in super().detect(frame)]

    found, _ = _blocks((0, 60, "hello", 75, 300, 0), seconds=2.0, reader=Roomy())
    (block,) = found
    left, top, right, bottom = (v * k for v, k in zip(block["box"], (270, 480, 270, 480), strict=True))
    # the glyphs are at 75..195 x 300..324; a few px around them, none cut off
    assert 70 <= left <= 75 and 295 <= top <= 300 and 195 <= right <= 200 and 324 <= bottom <= 329, block["box"]


def test_text_moved_a_few_px_is_not_read_again():
    np = pytest.importorskip("numpy")
    frames = [f for _, f in _video((0, 1, "hello", 75, 300, 0), (1, 2, "hello", 79, 302, 0), seconds=2 / FPS)]
    greys = [np.ascontiguousarray(f[..., 1]) for f in frames]
    old, new = Template(greys[0], (71, 296, 199, 328)), Template(greys[1], (75, 298, 203, 330))
    assert old.offsets(greys[1]) == (4, 4, 2, 2) and new.offsets(greys[1]) == (0, 0, 0, 0)
    (other,) = [f for _, f in _video((0, 1, "finger", 75, 300, 0), seconds=1 / FPS)]
    grey = np.ascontiguousarray(other[..., 1])
    assert old.offsets(grey) is None


def test_a_caption_without_its_first_word_is_the_next_caption():
    box = (0.35, 0.48, 0.63, 0.52)
    shown = [(i / 30, [Line(box, "wait why" if i < 6 else "why-", 0.95)]) for i in range(30)]
    found = blocks(shown, 1 / 30, 1.0, min_frames=5)
    assert [b["text"] for b in found] == ["wait why", "why-"]


def test_short_shared_letters_do_not_join_two_captions():
    before = "Yo, I'm driving and a hawk, afucking hawk hits my car"
    assert not same_text("Shits", before) and not same_text("Shits as it hits my car and", before)
    assert same_text("*noises o ure adorat", "*noises of pure adoration*")
    assert not same_text("No...", "Did you use the Eat Note on yourself?")
    assert same_text("they'll", "they'll be talking") and same_text("yourself?", "on yourself?")
    # a longer reading is the text only when it lasts
    assert best_text(["AudiE"] * 3 + ["Audi"] * 20, often=12) == "Audi"
    assert best_text(["Peak Audli"] * 13 + ["Peak Audi"] * 40, often=12) == "Peak Audi"


def test_the_same_word_shown_again_after_another_is_a_new_block():
    box = (0.4, 0.48, 0.6, 0.52)
    words = [("scale", 1)] * 10 + [("on", 2)] * 6 + [("scale", 3)] * 10
    shown = [(i / 30, [Line(box, word, 0.95, run=run)]) for i, (word, run) in enumerate(words)]
    assert [b["text"] for b in blocks(shown, 1 / 30, 1.0, min_frames=5)] == ["scale", "on", "scale"]


def test_low_confidence_readings_are_dropped():
    found, stats = _blocks((0, 30, "hello", 75, 300, 0), seconds=1.0, reader=FakeReader(score=0.3))
    assert found == [] and stats["recognised"] >= 1


def test_run_ocr_writes_ocr_json(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    (tmp_path / "reframe").mkdir()
    (tmp_path / "reframe/clip.mp4").write_bytes(b"")
    monkeypatch.setattr(stage, "probe", lambda video: (1080, 1920, 3.0, 30.0))
    out = stage.run_ocr(
        tmp_path, reader=FakeReader(), frames=lambda video: _video((0, 90, "hello", 75, 300, 0), seconds=3.0)
    )
    saved = json.loads((tmp_path / "ocr/ocr.json").read_text(encoding="utf-8"))
    assert saved == out and saved["fps"] == 30.0 and saved["duration_sec"] == 3.0
    (b,) = saved["blocks"]
    assert (b["text"], b["start"], b["end"], b["kind"]) == ("hello", 0.0, 3.0, "title")
    with pytest.raises(stage.OcrError, match="reframe"):
        stage.run_ocr(tmp_path / "nothing", reader=FakeReader())


@pytest.mark.parametrize("fps", [30, 60])
def test_the_rule_holds_wherever_the_text_starts(fps):
    """At least the minimum (3 by default) frames, from frame 0 and at any place between two full looks."""
    need = stage.min_still_frames()
    assert need == stage.MIN_STILL_FRAMES == 3
    for start in range(round(stage.DETECT_SEC * fps) + 2):
        for n in (need - 1, need):
            found, _ = _blocks((start, start + n, "does", 75, 300, 0), seconds=1.0, fps=fps)
            got = [(b["text"], b["start"], b["end"], b["kind"]) for b in found]
            want = [("does", round(start / fps, 3), round((start + n) / fps, 3), "subtitle")]
            assert got == (want if n == need else []), (start, n, got)


def test_a_replacement_splits_and_a_caption_that_grows_does_not():
    found, _ = _blocks((0, 15, "run", 75, 300, 0), (15, 30, "running", 75, 300, 0), seconds=1.0)
    assert [(b["text"], b["start"], b["end"]) for b in found] == [("run", 0.0, 0.5), ("running", 0.5, 1.0)]
    box, wide = (0.3, 0.6, 0.5, 0.65), (0.3, 0.6, 0.7, 0.65)

    def seen(second, run):
        return [(i / 30, [Line(box, "they'll", 0.9, run=1) if i < 15 else Line(wide, second, 0.9, run=run)])
                for i in range(30)]  # fmt: skip

    assert len(blocks(seen("they'll be talking", 2), 1 / 30, 1.0, min_frames=5)) == 1  # words added
    assert len(blocks(seen("they'llbe", 2), 1 / 30, 1.0, min_frames=5)) == 2  # other text on other pixels
    same = [(i / 30, [Line(box, "they'll" if i < 15 else "theyll", 0.9, run=1)]) for i in range(30)]
    assert len(blocks(same, 1 / 30, 1.0, min_frames=5)) == 1  # a misread letter: the old pixels hold


def test_the_same_text_shown_again_after_others_is_a_new_block():
    found, _ = _blocks(
        (0, 15, "hello", 75, 300, 0), (15, 24, "finger", 75, 300, 0), (24, 40, "hello", 75, 300, 0), seconds=2.0
    )
    assert [(b["text"], b["start"], b["end"]) for b in found] == [
        ("hello", 0.0, 0.5),
        ("finger", 0.5, 0.8),
        ("hello", 0.8, 1.333),
    ]


def test_two_short_stretches_with_a_gap_are_not_a_subtitle():
    found, _ = _blocks((10, 11, "does", 75, 300, 0), (15, 16, "does", 75, 300, 0), seconds=1.0)
    assert found == [], found


def test_a_faint_flash_ends_with_its_pixels():
    np = pytest.importorskip("numpy")
    flat = np.full((100, 100), 100, np.uint8)
    faint = flat.copy()
    faint[40:60, 20:80:4] = 140  # strokes too faint for the usual edge step
    template = Template(faint, (10, 30, 90, 70))
    assert template.holds(faint) and not template.holds(flat)
    assert not Template(flat, (10, 30, 90, 70)).holds(flat)  # nothing to tell by: no evidence, no hold


@pytest.mark.parametrize(("seconds", "translate"), [(0.1, True), (0.599, True), (0.6, True)])
def test_short_texts_are_translated_like_long_ones_and_speech_wins_over_the_length(seconds, translate):
    ocr = {"blocks": [{"id": 0, "start": 1.3, "end": 1.3 + seconds, "text": "hello there", "kind": "subtitle",
                       "script": "Latn", "lang": None, "box": [0.3, 0.6, 0.7, 0.66], "frames": []}]}  # fmt: skip
    (entry,) = plan(ocr, "ja")
    assert (entry["action"] == "translate") == translate
    assert zones([entry], None, Layout())  # our captions keep clear of it either way
    (heard,) = match_speech([entry], [Unit(1.0, 3.0, "hello there", "en")])
    assert heard["reason"] == "speech" and len(speech_matches([heard])) == 1
    assert overlay_texts([heard], "ja", 5.0) == []  # no overlay repeats the speech subtitle


def test_an_overlay_is_drawn_from_the_first_frame_of_its_text():
    cue = {"start": 17.467, "end": 19.6, "text": "テキスト", "boxes": [(17.467, 19.6, [0.2, 0.6, 0.8, 0.66])]}
    drawn = [x for x in build_ass([cue], "ja", 20.0).splitlines() if x.startswith("Dialogue") and "Replacement" in x]
    assert drawn and all(",0:00:17.46,0:00:19.60," in x for x in drawn)  # the frame at 17.4667 is covered


# --- the real models on a synthetic video ------------------------------------------------------------------------


def _models() -> bool:
    if importlib.util.find_spec("rapidocr") is None or not shutil.which("ffmpeg"):
        return False
    from lss.ocr.engine import DET_MODEL, KOREAN_MODEL, REC_MODEL, OcrError, _model

    try:
        return all(_model(m) for m in (DET_MODEL, REC_MODEL, KOREAN_MODEL))
    except OcrError:
        return False


needs_models = pytest.mark.skipif(not _models(), reason="needs the ocr extra, its models (docs/ocr.md) and ffmpeg")


def _render_video(path, texts, size=(540, 960), fps=10, seconds=4.0):
    """A moving background with captions drawn by Pillow: `texts` = [(start, end, text, (x, y))]."""
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(size=34)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
           "-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", "-c:v", "libx264", str(path)]  # fmt: skip
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        for i in range(int(seconds * fps)):
            t = i / fps
            im = Image.new("RGB", size, ((60 + 8 * i) % 180, 110, (90 + 5 * i) % 180))
            d = ImageDraw.Draw(im)
            d.ellipse((50 + 10 * i, 200, 250 + 10 * i, 400), fill=(200, 160, 120))  # something that moves
            for a, b, text, (x, y) in texts:
                if a <= t < b:
                    d.text((x, y), text, font=font, fill="white", stroke_width=3, stroke_fill="black")
            p.stdin.write(im.tobytes())
        p.stdin.close()
    assert p.returncode == 0


@needs_models
def test_real_models_find_the_subtitles_and_their_times(tmp_path):
    (tmp_path / "reframe").mkdir()
    _render_video(
        tmp_path / "reframe/clip.mp4",
        [(0.5, 2.0, "Where is my ball", (110, 680)), (2.0, 3.5, "I hid it again", (130, 680)),
         (0.0, 4.0, "POV: the cat wins", (100, 120))],
    )  # fmt: skip
    out = stage.run_ocr(tmp_path)
    found = {b["text"]: b for b in out["blocks"] if b["kind"] != "scene"}
    assert set(found) == {"Where is my ball", "I hid it again", "POV: the cat wins"}, found
    ball, hid, pov = found["Where is my ball"], found["I hid it again"], found["POV: the cat wins"]
    assert abs(ball["start"] - 0.5) <= 0.2 and abs(ball["end"] - 2.0) <= 0.2
    assert abs(hid["start"] - 2.0) <= 0.2 and abs(hid["end"] - 3.5) <= 0.2
    assert pov["kind"] == "title" and pov["box"][1] < 0.15 < pov["box"][3]
    assert 0.69 < ball["box"][1] < 0.72 and ball["box"][3] < 0.77  # the box sits on the text, not below it


def test_the_minimum_of_still_frames_is_one_setting_and_the_environment_overrides_it(monkeypatch):
    monkeypatch.delenv(stage.MIN_STILL_ENV, raising=False)
    assert stage.min_still_frames() == stage.MIN_STILL_FRAMES == 3
    for bad in ("", "0", "-1", "two", "2.5"):
        monkeypatch.setenv(stage.MIN_STILL_ENV, bad)
        assert stage.min_still_frames() == 3  # a bad value is ignored
    shown = ((10, 12, "does", 75, 300, 0),)  # two frames
    assert _blocks(*shown, seconds=1.0)[0] == []
    monkeypatch.setenv(stage.MIN_STILL_ENV, "2")
    assert stage.min_still_frames() == 2
    assert [b["text"] for b in _blocks(*shown, seconds=1.0)[0]] == ["does"]
    monkeypatch.setenv(stage.MIN_STILL_ENV, "5")
    assert _blocks((10, 14, "does", 75, 300, 0), seconds=1.0)[0] == []
