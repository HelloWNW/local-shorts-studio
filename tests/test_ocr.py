"""ocr stage: text lines per frame -> timed blocks, the reading cache, ocr.json; the real models on synthetic video."""

import importlib.util
import json
import shutil
import subprocess

import pytest

from lss.ocr import stage
from lss.ocr.engine import Reading
from lss.ocr.track import Line, best_text, blocks, group_lines, join_lines, kind_of, same_text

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
        ("hello there", 0.9, 2.9, "subtitle"),
        ("goodbye now", 2.9, 4.5, "subtitle"),
    ]  # a new text at the same place is a new block
    assert found[0]["box"] == list(SUB) and len(found[0]["frames"]) == 10
    assert found[0]["lang"] is None and found[0]["script"] == "Latn"


def test_a_caption_shown_word_by_word_is_one_block_with_all_its_words():
    words = ["they'll", "they'll be talking", "they'll be talking about this"]
    shown = [(1.0 + 0.4 * i, 1.4 + 0.4 * i, [((0.2, 0.7, 0.3 + 0.2 * i, 0.74), w)]) for i, w in enumerate(words)]
    shown.append((2.2, 3.0, [((0.2, 0.7, 0.7, 0.74), words[-1])]))
    (b,) = blocks(frames(*shown), STEP, 6.0)
    assert b["text"] == "they'll be talking about this" and (b["start"], b["end"]) == (0.9, 2.9)


def test_a_title_wiped_off_line_by_line_stays_one_block():
    title = [(SUB, "first time unboxing"), (SUB2, "antimatter with my cat")]
    wiped = [((0.2, 0.70, 0.35, 0.74), "firs"), ((0.25, 0.745, 0.4, 0.785), "antima")]
    (b,) = blocks(frames((0.0, 4.0, title), (4.0, 4.6, wiped)), STEP, 6.0)
    assert b["text"] == "first time unboxing antimatter with my cat" and b["end"] == 4.5 and b["lines"] == 2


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
    assert b["text"] == "making friends in Türkiye" and (b["start"], b["end"]) == (0.0, 2.9)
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


class FakeReader:
    """Boxes and texts per frame from a script; counts the readings."""

    def __init__(self, boxes, texts):
        self.boxes, self.texts, self.reads = boxes, texts, 0
        self.i = -1

    def detect(self, frame):
        self.i += 1
        return self.boxes[self.i]

    def read(self, crop):
        self.reads += 1
        return Reading(self.texts[self.i], 0.9)


def test_a_line_is_read_again_only_when_its_box_changes_or_after_a_while():
    np = pytest.importorskip("numpy")
    picture = np.zeros((960, 540, 3), np.uint8)
    box, other = (100, 600, 440, 650), (100, 600, 300, 650)
    boxes = [[box]] * 8 + [[other]] * 2 + [[]]
    texts = ["hello"] * 8 + ["bye", "bye", ""]
    many = FakeReader([[box]] * 12, ["hello"] * 12)
    stage.read_frames(((i * STEP, picture) for i in range(12)), many)
    assert many.reads == 2  # read again after REREAD_SEC (2 s), even if the box stayed
    reader = FakeReader(boxes, texts)
    seen, stats = stage.read_frames(((i * STEP, picture) for i in range(11)), reader)
    assert reader.reads == 2  # at 0 s, at 1.6 s (new box)
    assert stats == {"frames": 11, "boxes": 10, "recognised": 2, "width": 540, "height": 960}
    assert seen[0][1] == [Line((100 / 540, 600 / 960, 440 / 540, 650 / 960), "hello", 0.9)]
    assert seen[-1][1] == []


def test_low_confidence_readings_are_dropped():
    np = pytest.importorskip("numpy")

    class Unsure(FakeReader):
        def read(self, crop):
            return Reading("~~", 0.3)

    seen, _ = stage.read_frames([(0.0, np.zeros((960, 540, 3), np.uint8))], Unsure([[(1, 1, 100, 40)]], [""]))
    assert seen == [(0.0, [])]


def test_run_ocr_writes_ocr_json(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    (tmp_path / "reframe").mkdir()
    (tmp_path / "reframe/clip.mp4").write_bytes(b"")
    monkeypatch.setattr(stage, "probe", lambda video: (1080, 1920, 3.0))
    picture = np.zeros((960, 540, 3), np.uint8)
    reader = FakeReader([[(100, 600, 440, 650)]] * 15, ["hello"] * 15)
    out = stage.run_ocr(tmp_path, reader=reader, frames=lambda video: ((i * STEP, picture) for i in range(15)))
    saved = json.loads((tmp_path / "ocr/ocr.json").read_text(encoding="utf-8"))
    assert saved == out and saved["fps"] == 5.0 and saved["duration_sec"] == 3.0
    (b,) = saved["blocks"]
    assert (b["text"], b["start"], b["end"], b["kind"]) == ("hello", 0.0, 2.9, "subtitle")
    with pytest.raises(stage.OcrError, match="reframe"):
        stage.run_ocr(tmp_path / "nothing", reader=reader)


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
