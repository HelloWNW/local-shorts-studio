"""ocr stage: text lines per frame -> timed blocks, the reading cache, ocr.json; the real models on synthetic video."""

import importlib.util
import json
import math
import shutil
import subprocess

import pytest

from lss.ocr import stage
from lss.ocr.change import Template, shift
from lss.ocr.engine import Reading
from lss.ocr.track import Line, best_text, blocks, group_lines, join_lines, kind_of, moves_with_picture, same_text
from lss.subs.ass import Layout, build_ass
from lss.subs.burned import match_speech, overlay_texts, plan, speech_matches, zones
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


def test_lines_under_each_other_are_one_block():
    (block,) = group_lines([Line(SUB2, "with my cat", 0.9), Line(SUB, "first time unboxing", 0.8)])
    assert block[1] == "first time unboxing with my cat" and block[3] == 2
    assert block[0] == (0.2, 0.70, 0.8, 0.785)
    apart = group_lines([Line(SUB, "a line", 0.9), Line((0.2, 0.2, 0.8, 0.24), "a title", 0.9)])
    assert [b[1] for b in apart] == ["a title", "a line"]
    assert join_lines(["猫が", "来た"]) == "猫が来た" and join_lines(["a", "猫"]) == "a 猫"
    # a piece of a line found twice by the detector is not a second line
    (only,) = group_lines([Line(SUB, "they'll be talking", 0.9), Line((0.5, 0.705, 0.7, 0.735), "talk", 0.9)])
    assert only[1] == "they'll be talking"
    # a line the detector cut in two: apart, or overlapping (as found in a real reel at 540 x 960)
    cut = [Line((0.178, 0.359, 0.396, 0.407), "*noises o", 0.9), Line((0.465, 0.371, 0.694, 0.4), "ure adorat", 0.8)]
    (one,) = group_lines(cut)
    assert one[1] == "*noises o ure adorat" and one[0] == (0.178, 0.359, 0.694, 0.407) and one[3] == 1
    cut = [Line((0.178, 0.36, 0.431, 0.406), "*noises of", 0.9), Line((0.415, 0.365, 0.813, 0.406), "f pure", 0.9)]
    assert len(group_lines(cut)) == 1
    far = [Line((0.05, 0.36, 0.3, 0.4), "left", 0.9), Line((0.7, 0.36, 0.95, 0.4), "right", 0.9)]
    assert len(group_lines(far)) == 2  # two texts on one level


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
    (b,) = blocks(frames((0.0, 4.0, title), (4.0, 4.6, wiped)), STEP, 6.0)
    assert b["text"] == "first time unboxing antimatter with my cat" and b["end"] == 4.6 and b["lines"] == 2


def test_a_list_written_line_by_line_has_a_state_per_line():
    """Twingo (review 2026-12-16): "Christmas List: BMW / Twingo / YOU" is written item by item. The translation
    named the last item seconds before it was written, because the block had only its final text."""
    head, bmw, twingo, you = (
        ((0.2, 0.27, 0.78, 0.31), "Christmas List:"),
        ((0.25, 0.32, 0.5, 0.36), "BMW"),
        ((0.25, 0.37, 0.55, 0.41), "Twingo"),
        ((0.25, 0.42, 0.45, 0.46), "YOU"),
    )
    shown = [(0.0, 2.0, [head, bmw]), (2.0, 3.0, [head, bmw, twingo]), (3.0, 3.2, [head, bmw])]  # a line missed
    shown += [(3.2, 5.2, [head, bmw, twingo]), (5.2, 9.0, [head, bmw, twingo, you])]  # for a frame: no new state
    (b,) = blocks(frames(*shown, until=9.0), STEP, 9.0)
    assert b["text"] == "Christmas List: BMW Twingo YOU"
    assert b["states"] == [
        {"t": 0.0, "text": "Christmas List: BMW"},
        {"t": 2.0, "text": "Christmas List: BMW Twingo"},
        {"t": 5.2, "text": "Christmas List: BMW Twingo YOU"},
    ]
    # a caption shown word by word on one line, and a block wiped off, have one state only
    words = [
        (1.0 + 0.4 * i, 1.4 + 0.4 * i, [((0.2, 0.7, 0.3 + 0.2 * i, 0.74), w)]) for i, w in enumerate(["a", "a b c"])
    ]
    assert "states" not in blocks(frames(*words), STEP, 6.0)[0]
    title = [(SUB, "first time unboxing"), (SUB2, "antimatter with my cat")]
    assert "states" not in blocks(frames((0.0, 4.0, title), (4.0, 4.6, title[:1])), STEP, 6.0)[0]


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
    assert kind_of("hello there", still, 1, 0.0, 2.0, 12.0) == "subtitle"
    assert kind_of("POV: making friends", still, 1, 0.0, 11.0, 12.0) == "title"
    moving = [(0.2, 0.3 + 0.02 * i, 0.5, 0.34 + 0.02 * i) for i in range(5)]
    assert kind_of("EXIT", moving, 1, 0.0, 2.0, 12.0) == "scene"  # moves with the camera
    assert kind_of("tiny print", [(0.4, 0.5, 0.6, 0.51)] * 3, 1, 0.0, 2.0, 12.0) == "scene"
    assert kind_of("@someone", [(0.03, 0.9, 0.3, 0.94)] * 3, 1, 0.0, 2.0, 12.0) == "scene"  # off to the side
    assert kind_of("寺", [(0.5, 0.9, 0.7, 0.95)] * 3, 1, 0.0, 2.0, 12.0) == "scene"  # one letter
    assert kind_of("cut off sign", [(0.3, 0.95, 0.7, 0.999)] * 3, 1, 0.0, 2.0, 12.0) == "scene"  # at the edge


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
    return blocks(seen, 1 / fps, seconds, 480 / 270, math.ceil(stage.STABLE_SEC * fps - 1e-6)), stats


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
    found, _ = _blocks((14, 20, "does", 75, 300, 0), (40, 43, "hello", 75, 100, 0), seconds=2.0)
    assert [(b["text"], b["start"], b["end"]) for b in found] == [("does", 0.467, 0.667)]


@pytest.mark.parametrize(("fps", "frames"), [(30, 5), (60, 9)])
def test_overlay_text_holds_still_for_at_least_a_sixth_of_a_second(fps, frames):
    line = Line((0.3, 0.6, 0.7, 0.66), "hello there", 0.9)
    shaky = Line(line.box, line.text, line.score, still=False)
    short = [(i / fps, [line] if i < frames - 1 else []) for i in range(30)]
    assert blocks(short, 1 / fps, 1.0, min_frames=frames) == []
    held = [(i / fps, [line] if i < frames else []) for i in range(30)]
    assert blocks(held, 1 / fps, 1.0, min_frames=frames)[0]["kind"] == "subtitle"
    moved = [(i / fps, [shaky] if i < frames else []) for i in range(30)]
    assert blocks(moved, 1 / fps, 1.0, min_frames=frames)[0]["kind"] == "scene"  # its pixels never held


def test_text_that_moves_with_the_picture_is_part_of_the_scene():
    found, _ = _blocks((0, 60, "hello", 30, 200, 2), seconds=2.0)
    assert found and all(b["kind"] == "scene" for b in found), found
    held = [(0.3 + 0.001 * i, 0.5 + 0.0015 * i, 0.55 + 0.001 * i, 0.54 + 0.0015 * i) for i in range(20)]
    assert kind_of("DEATH NOTE", held, 1, 0.0, 2.0, 12.0) == "scene"  # drifts across and down
    wider = [(0.3, 0.5, 0.45 + 0.01 * i, 0.54) for i in range(20)]
    assert kind_of("a caption that grows", wider, 1, 0.0, 2.0, 12.0) == "subtitle"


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
    assert not old.holds(greys[1]) and old.moved(greys[1], new)
    (other,) = [f for _, f in _video((0, 1, "finger", 75, 300, 0), seconds=1 / FPS)]
    grey = np.ascontiguousarray(other[..., 1])
    assert not old.moved(grey, Template(grey, (71, 296, 199, 328)))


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
    """At least 0.15 s: 5 frames at 30 fps, 9 at 60, from frame 0 and at any place between two full looks."""
    need = math.ceil(stage.STABLE_SEC * fps - 1e-6)
    assert need == {30: 5, 60: 9}[fps]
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
    assert len(blocks(seen("they'llbe", 1), 1 / 30, 1.0, min_frames=5)) == 1  # the old pixels hold


def test_two_short_stretches_with_a_gap_are_not_a_subtitle():
    found, _ = _blocks((10, 13, "does", 75, 300, 0), (15, 18, "does", 75, 300, 0), seconds=1.0)
    assert all(b["kind"] == "scene" for b in found), found


def test_a_faint_flash_ends_with_its_pixels():
    np = pytest.importorskip("numpy")
    flat = np.full((100, 100), 100, np.uint8)
    faint = flat.copy()
    faint[40:60, 20:80:4] = 140  # strokes too faint for the usual edge step
    template = Template(faint, (10, 30, 90, 70))
    assert template.holds(faint) and not template.holds(flat)
    assert not Template(flat, (10, 30, 90, 70)).holds(flat)  # nothing to tell by: no evidence, no hold


def test_the_picture_moving_with_a_box_makes_it_scene():
    at = {i / 10: (0.3 + 0.01 * i, 0.5, 0.6 + 0.01 * i, 0.54) for i in range(5)}  # one axis only
    frames = [(t, [Line(box, "DEATH NOTE", 0.9, at=t)]) for t, box in at.items()]

    def follows(t0, t1, box):
        return (0.1 * (t1 - t0), 0.0)

    def kinds(background):
        return [b["kind"] for b in blocks(frames, 0.1, 1.0, background=background)]

    assert kinds(follows) == ["scene"]
    assert kinds(lambda *a: (0.0, 0.0)) == kinds(None) == ["subtitle"]  # the picture stands still
    grows = {t: (0.3, 0.5, 0.6 + t / 10, 0.54) for t in at}
    assert not moves_with_picture(grows, follows)


def test_a_cover_read_while_held_still_is_scene_and_the_captions_stay():
    def cover(i):
        return Line((0.3 + 0.01 * i, 0.3 + 0.012 * i, 0.6 + 0.01 * i, 0.34 + 0.012 * i), "DEATH NOTE", 0.9)

    said = Line((0.2, 0.7, 0.8, 0.74), "why is my death note here", 0.9)
    shown = [(i / 10, [cover(i)]) for i in range(8)]
    shown += [(2 + i / 10, [said, Line((0.3, 0.3, 0.6, 0.34), "XEATH NOTE", 0.9)]) for i in range(8)]
    shown += [(2.8 + i / 10, [said]) for i in range(8)]
    found = blocks(shown, 0.1, 6.0)
    assert [(b["text"], b["kind"]) for b in found] == [
        ("DEATH NOTE", "scene"),
        ("XEATH NOTE", "scene"),
        ("why is my death note here", "subtitle"),
    ]


def test_the_shift_of_the_picture_is_measured_around_the_box():
    np = pytest.importorskip("numpy")
    picture = np.random.default_rng(1).integers(0, 255, (30, 20)).astype(np.uint8)
    before = np.repeat(np.repeat(picture, 8, 0), 8, 1)
    after = np.roll(before, (3, 5), (0, 1))
    assert shift(before, after, (60, 100, 100, 120)) == (5, 3)
    assert shift(np.full((240, 160), 9, np.uint8), after, (60, 100, 100, 120)) is None


@pytest.mark.parametrize(("seconds", "translate"), [(0.15, False), (0.599, False), (0.6, True)])
def test_short_texts_keep_their_zone_and_speech_wins_over_the_length(seconds, translate):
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
