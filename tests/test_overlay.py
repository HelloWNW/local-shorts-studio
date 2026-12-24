"""Translations over burned-in text: one draw per line, centred on the detected box, white with a black stroke,
and (in blur mode) the source rectangle under it softened in exactly the same frames."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
from fractions import Fraction

import pytest

from lss.classes.model import Edit, SubtitleLook
from lss.orchestrator.request import Captions, JobRequest
from lss.render import effects as fx
from lss.render import ffmpeg as ff
from lss.render.stage import RenderError, burned_in_mode, colour_record
from lss.subs import overlay as ov
from lss.subs.ass import (
    FAMILIES,
    HEIGHT,
    SPEAKER_FILLS,
    WIDTH,
    Layout,
    _contrast,
    _luminance,
    _rgb,
    build_ass,
    commentary_colours,
    dialogue_colours,
)

FULL, BANDS = Layout(), Layout(top=250, bottom=90)
JA = FAMILIES["Noto Sans CJK JP"]["ja"]
EN = FAMILIES["Noto Sans CJK JP"]["en"]
FPS30 = Fraction(30)


def cue(i, box, text="外国語です", start=0.0, end=2.0, boxes=None, beside=()):
    return {"id": i, "start": start, "end": end, "text": text, "source": "overlay", "state": start,
            "boxes": boxes or [(start, end, list(box))], "beside": list(beside)}  # fmt: skip


def draws(cues, layout=FULL, fps=FPS30, mode="plain", lang="ja", **kw):
    font = JA if lang == "ja" else EN
    return ov.plan(cues, lang=lang, layout=layout, font=font, fps=fps, mode=mode, **kw)


# ---------- time ----------


def test_frames_follow_the_ocr_times_and_ass_rounds_down():
    # Frame 524 at 30 fps is 17.4667 s: JSON has 17.467, ASS has 17.46 (never 17.47, one frame late).
    assert ov.frame_at(17.467, FPS30) == 524 and ov.frame_cs(524, FPS30) == 1746
    assert ov.frame_at(17.4, FPS30) == 522  # not on a boundary: the first frame at or after
    assert ov.frame_at(0.0, FPS30) == 0 and ov.frame_cs(0, FPS30) == 0
    ntsc = Fraction(30000, 1001)
    assert ov.frame_at(1.001, ntsc) == 30 and ov.frame_cs(30, ntsc) == 100  # 1.001 s -> 1.00
    assert ov.frame_cs(60, Fraction(60)) == 100 and ov.frame_at(0.5, Fraction(24)) == 12


def test_the_stop_frame_is_not_drawn():
    (d,) = draws([cue(1, (0.2, 0.62, 0.8, 0.67), start=1.0, end=2.0)]).draws
    assert (d.first, d.stop) == (30, 60) and d.cs == (100, 200)
    ass = build_ass([cue(1, (0.2, 0.62, 0.8, 0.67), start=1.0, end=2.0)], "ja", 4, overlays=[d])
    row = next(x for x in ass.splitlines() if ",Replacement," in x and x.startswith("Dialogue"))
    assert row.split(",")[1:3] == ["0:00:01.00", "0:00:02.00"]


# ---------- centre ----------


def test_the_anchor_is_the_centre_of_the_detected_box():
    box = (0.2, 0.62, 0.8, 0.67)
    assert draws([cue(1, box)]).draws[0].anchor == (540, 1238)  # full bleed: 1920 * 0.645
    assert draws([cue(1, box)], BANDS).draws[0].anchor == (540, 1318)  # 250/90 bands: y = 1920 f + 80
    wide = draws([cue(1, (0.2, 0.62, 0.8, 0.67))]).draws[0]
    small = draws([cue(1, (0.45, 0.63, 0.55, 0.66))]).draws[0]
    assert wide.px == small.px  # sized for reading, not for the box
    assert small.anchor[0] == 540


def test_a_wider_clip_is_cropped_like_the_video_graph():
    # 1920x1080 landscape: scaled to cover 1080x1920 (x1.7778), the middle 1080 columns remain.
    x1, y1, x2, y2 = ov.project((0.4, 0.4, 0.6, 0.5), FULL, (1920, 1080))
    assert round((x1 + x2) / 2) == 540 and round((y1 + y2) / 2) == 864  # 45 % of 1920


def test_text_is_white_with_a_black_stroke_and_nothing_is_covered_or_clipped():
    d = draws([cue(1, (0.2, 0.62, 0.8, 0.67))]).draws
    ass = build_ass([cue(1, (0.2, 0.62, 0.8, 0.67))], "ja", 4, overlays=d)
    style = next(x for x in ass.splitlines() if x.startswith("Style: Replacement"))
    assert style.split(",")[3:7] == ["&H00FFFFFF", "&H00FFFFFF", "&H00000000", "&H00000000"]
    row = next(x for x in ass.splitlines() if x.startswith("Dialogue") and ",Replacement," in x)
    assert r"\an5\pos(540,1238)" in row and r"\1c&HFFFFFF&\3c&H000000&" in row and r"\bord" in row
    assert r"\p1" not in ass and r"\clip" not in ass and row.split(",")[4] == "ocr1"


def test_a_class_cannot_recolour_the_translation():
    look = SubtitleLook(primary="#102030", outline="#405060", accent="#708090")
    d = draws([cue(1, (0.2, 0.62, 0.8, 0.67))]).draws
    ass = build_ass([cue(1, (0.2, 0.62, 0.8, 0.67))], "ja", 4, overlays=d, look=look)
    style = next(x for x in ass.splitlines() if x.startswith("Style: Replacement"))
    assert style.split(",")[3:7] == ["&H00FFFFFF", "&H00FFFFFF", "&H00000000", "&H00000000"]


# ---------- rows ----------


def test_two_stacked_lines_get_two_centres_and_do_not_touch():
    a, b = (0.2, 0.60, 0.8, 0.64), (0.2, 0.642, 0.8, 0.682)
    res = draws([cue(0, a, beside=[(0.0, 2.0, b, 1)]), cue(1, b, "にぎょうめです", beside=[(0.0, 2.0, a, 0)])])
    first, second = res.draws
    assert (first.anchor[1], second.anchor[1]) == (1190, 1271) and {first.id, second.id} == {"ocr0", "ocr1"}
    assert first.bounds[3] + ov.GAP <= second.bounds[1]
    assert first.px >= ov.FLOOR_PX["ja"] and second.px >= ov.FLOOR_PX["ja"]


def test_lines_with_no_room_between_them_are_left_out_and_reported():
    a, b = (0.2, 0.60, 0.8, 0.64), (0.2, 0.6205, 0.8, 0.66)  # centres 38 px apart
    res = draws([cue(0, a), cue(1, b)])
    assert res.draws == [] and res.counts() == {"no_fit": 2}


def test_a_kept_line_is_never_covered():
    kept = (0.2, 0.67, 0.8, 0.71)
    near = draws([cue(0, (0.2, 0.62, 0.8, 0.66), beside=[(0.0, 2.0, kept, 5)])]).draws[0]
    alone = draws([cue(0, (0.2, 0.62, 0.8, 0.66))]).draws[0]
    assert near.bounds[3] <= ov.project(kept, FULL)[1] and near.px <= alone.px


def test_a_long_text_takes_two_rows_before_it_gets_small():
    text = "これはとても長い翻訳の文章で一行には収まりません"
    d = draws([cue(0, (0.2, 0.62, 0.8, 0.67), text)]).draws[0]
    assert len(d.rows) == 2 and "".join(d.rows) == text
    assert d.bounds[0] >= ov.SAFE_X and d.bounds[2] <= WIDTH - ov.SAFE_X


def test_the_size_follows_the_class_within_its_limits():
    assert ov.target_px("ja", None) == 76 and ov.target_px("en", None) == 64
    assert ov.target_px("ja", 0.6) == 52 and ov.target_px("ja", 1.4) == 90
    assert ov.target_px("en", 0.6) == 44 and ov.target_px("en", 1.4) == 76
    assert ov.stroke_for(76) == 6 and ov.stroke_for(30) == 4 and ov.stroke_for(120) == 7


def test_a_box_that_moves_makes_one_draw_at_the_mean_and_one_that_is_cropped_none():
    moved = cue(2, (0, 0, 0, 0), boxes=[(0.0, 1.0, [0.2, 0.62, 0.8, 0.67]), (1.0, 2.0, [0.2, 0.30, 0.8, 0.35])])
    [d] = draws([moved]).draws
    assert d.anchor == (540, 931)  # the mean of the two centres: equal times
    assert (d.first, d.stop, d.cs) == (0, 60, (0, 200))
    assert draws([cue(3, (0.2, 0.0, 0.8, 0.02))], BANDS).skipped[0]["reason"] == "cropped"  # in the title band
    assert draws([cue(4, (0.2, 0.62, 0.8, 0.67), start=1.0, end=1.0)]).skipped[0]["reason"] == "no_time"


# Reel 02 of the batch: a printed title read in six stretches, the text of its translation never changing.
REEL02 = [
    (7.433, 18.3, [0.1833, 0.1292, 0.687, 0.1667]),
    (18.3, 20.3, [0.1815, 0.1292, 0.7185, 0.1677]),
    (20.3, 20.7, [0.1778, 0.1271, 0.5296, 0.1688]),
    (20.7, 20.8, [0.1796, 0.126, 0.5074, 0.1688]),
    (20.8, 21.2, [0.1944, 0.1281, 0.5185, 0.1677]),
    (21.2, 22.8, [0.1815, 0.1292, 0.7185, 0.1677]),
]
REEL02_ENTRY = {
    "id": 2, "start": 7.433, "end": 22.8, "action": "translate", "box": REEL02[0][2], "text": "え、私きれいになった？",
    "source_text": "뭐야나예뻐짐?", "source_lang": "ko", "kind": "subtitle", "min_sec": 3.0,
    "slices": [{"start": a, "end": b, "boxes": [box]} for a, b, box in REEL02],
}  # fmt: skip


def reel02_cues():
    from lss.subs.burned import overlay_texts

    cues = overlay_texts([REEL02_ENTRY], "ja", 30.0)
    assert len(cues) == 1 and len(cues[0]["boxes"]) == 6
    return cues


def test_a_title_that_keeps_its_translation_is_drawn_at_one_place_for_its_whole_run():
    res = draws(reel02_cues(), src_size=(1080, 1920))
    [d] = res.draws
    assert res.skipped == []
    assert d.anchor == (469, 284) and (d.first, d.stop) == (223, 684)
    assert d.cs == (743, 2280) and d.start == 7.433 and d.end == 22.8
    assert ov.frame_cs(d.stop, FPS30) == d.cs[1] and len(d.rows) == 1
    left, top, right, bottom = d.bounds  # outlined text, at the emitted anchor, inside the picture
    assert (left + right) / 2 == pytest.approx(469) and (top + bottom) / 2 == pytest.approx(284)
    assert left >= ov.SAFE_X and right <= WIDTH - ov.SAFE_X and top >= 0 and bottom <= HEIGHT
    ass = build_ass([], "ja", 30.0, overlays=res.draws)
    assert [r.split(",")[1:4] for r in ass.splitlines() if r.startswith("Dialogue:") and "Replacement" in r] == [
        ["0:00:07.43", "0:00:22.80", "Replacement"]
    ]
    assert len(re.findall(r"\\pos\(", ass)) == 1


def test_blur_mode_keeps_one_record_per_slice_with_the_same_text_geometry():
    res = draws(reel02_cues(), mode="blur", src_size=(1080, 1920))
    assert res.skipped == []
    assert [(d.first, d.stop) for d in res.draws] == [
        (223, 549), (549, 609), (609, 621), (621, 624), (624, 636), (636, 684)
    ]  # fmt: skip
    assert {(d.anchor, d.rows, d.px, d.stroke, d.bounds) for d in res.draws} == {
        ((469, 284), res.draws[0].rows, 76, 6, res.draws[0].bounds)
    }
    assert [list(d.box) for d in res.draws] == [b for _, _, b in REEL02]
    assert [d.region for d in res.draws] == [
        (192, 244, 554, 82), (192, 244, 588, 82), (188, 240, 388, 90), (188, 236, 364, 94), (204, 240, 360, 86),
        (192, 244, 588, 82),
    ]  # fmt: skip


def test_a_changed_state_that_reuses_the_id_is_its_own_run():
    one = cue(5, (0.2, 0.40, 0.6, 0.44), text="最初", start=0.0, end=2.0,
              boxes=[(0.0, 1.0, [0.2, 0.40, 0.6, 0.44]), (1.0, 2.0, [0.3, 0.40, 0.7, 0.44])])  # fmt: skip
    two = cue(5, (0.1, 0.40, 0.4, 0.44), text="次", start=2.0, end=4.0)
    res = draws([one, two])
    assert [(d.text, d.first, d.stop) for d in res.draws] == [("最初", 0, 60), ("次", 60, 120)]
    assert [d.anchor[0] for d in res.draws] == [486, 270]  # mean of 432 and 540 / the second one alone


def test_a_title_near_the_edge_with_a_late_neighbour_keeps_one_place_and_stays_clear():
    title = cue(1, (0, 0, 0, 0), text="とても長いタイトルの文字", start=0.0, end=4.0,
                boxes=[(0.0, 2.0, [0.72, 0.30, 0.98, 0.34]), (2.0, 4.0, [0.70, 0.30, 0.94, 0.34])])  # fmt: skip
    late = cue(2, (0.7, 0.36, 0.98, 0.40), text="あとから来る別の文章", start=2.0, end=4.0)
    res = draws([title, late])
    assert res.skipped == []
    by_id = {d.id: d for d in res.draws}
    assert set(by_id) == {"ocr1", "ocr2"}
    t, n = by_id["ocr1"], by_id["ocr2"]
    assert (t.first, t.stop) == (0, 120) and (n.first, n.stop) == (60, 120)
    assert t.anchor[0] == round((0.85 * 1080 + 0.82 * 1080) / 2)  # one mean position, rounded once
    assert t.bounds[0] >= ov.SAFE_X and t.bounds[2] <= WIDTH - ov.SAFE_X
    assert ov._clear(t.bounds, n.bounds)  # simultaneous, never touching
    assert t.px <= draws([title]).draws[0].px  # the neighbour's arrival counts for the whole run
    assert t.anchor == draws([title, late]).draws[0].anchor == draws([title]).draws[0].anchor


def test_a_run_with_no_room_beside_its_neighbour_keeps_what_per_read_placement_draws():
    title = cue(1, (0, 0, 0, 0), text="とても長いタイトルの文字", start=0.0, end=4.0,
                boxes=[(0.0, 2.0, [0.2, 0.30, 0.8, 0.34]), (2.0, 4.0, [0.2, 0.30, 0.8, 0.34])])  # fmt: skip
    twin = cue(2, (0.2, 0.30, 0.8, 0.34), text="同じ場所の別の文章", start=2.0, end=4.0)
    res = draws([title, twin])
    assert [(s["id"], s["reason"]) for s in res.skipped] == [("ocr1", "no_fit"), ("ocr2", "no_fit")]
    assert [(d.id, d.first, d.stop) for d in res.draws] == [("ocr1", 0, 60)]  # the read before the neighbour
    assert [f["id"] for f in res.fixed_fallback] == ["ocr1", "ocr2"]


@pytest.mark.parametrize("kept", [False, True])
def test_only_boxes_read_at_the_same_time_limit_a_run(kept):
    title = cue(1, (0, 0, 0, 0), text="左側", start=0.0, end=8.0,
                boxes=[(0.0, 4.0, [0.2, 0.3, 0.7, 0.34]), (4.0, 8.0, [0.2, 0.3, 0.5, 0.34])])  # fmt: skip
    right = [0.65, 0.3, 0.85, 0.34]
    if kept:
        res = draws([{**title, "beside": [(4.0, 8.0, right, 2)]}])
        assert [d.id for d in res.draws] == ["ocr1"] and res.skipped == []
        assert res.draws[0].anchor[0] == 432
    else:
        res = draws([title, cue(2, right, text="右側", start=4.0, end=8.0)])
        assert res.skipped == []
        assert [(d.id, d.anchor[0], d.first, d.stop) for d in res.draws] == [
            ("ocr1", 432, 0, 240),
            ("ocr2", 810, 120, 240),
        ]
        assert ov._clear(res.draws[0].bounds, res.draws[1].bounds)


def _apart(a, b):
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


@pytest.mark.parametrize("kept", [False, True])
def test_a_fixed_title_wraps_to_stay_clear_of_a_diagonal_neighbour(kept):
    boxes = [(0.0, 4.0, [0.20, 0.30, 0.42, 0.33]), (4.0, 8.0, [0.20, 0.27, 0.42, 0.30])]
    other = [0.45, 0.31, 0.65, 0.34]
    title = cue(1, boxes[0][2], text="ここは東京都です", end=8.0, boxes=boxes,
                beside=[(4.0, 8.0, other, 2)] if kept else ())  # fmt: skip
    second = [] if kept else [cue(2, other, text="右側", start=4.0, end=8.0)]
    got = draws([title, *second])

    assert not got.skipped
    first = got.draws[0]
    assert len(first.rows) == 2
    neighbour = ov.project(other, FULL) if kept else got.draws[1].bounds
    assert _apart(first.bounds, neighbour)


def reel03_cues(with_pieces=True):
    """OCR rows 49-52 of reel 03: "my" is read again inside the line "femurs"."""
    from lss.subs.burned import overlay_texts

    def row(i, source, text, start, end, box):
        return {"id": i, "start": start, "end": end, "kind": "subtitle", "source_text": source, "source_lang": "en",
                "text": text, "action": "translate", "box": box, "print_mode": True, "min_sec": 3.0,
                "frames": [{"t": start, "box": box}]}  # fmt: skip

    my = [0.3, 0.4646, 0.4093, 0.4958]
    rows = [
        row(49, "hurt", "痛いんです", 36.333, 38.0, [0.4185, 0.501, 0.5889, 0.5448]),
        row(50, "femurs", "大腿骨が", 36.467, 38.0, [0.2907, 0.449, 0.7148, 0.5062]),
        row(51, "my", "私の", 36.6, 36.8, my),
        row(52, "my", "私の", 37.2, 37.567, my),
    ]
    return overlay_texts(rows if with_pieces else rows[:2], "ja", 58.236)


@pytest.mark.parametrize("mode", ["plain", "blur"])
def test_a_word_read_again_inside_its_line_does_not_compete_with_it(mode):
    res = draws(reel03_cues(), mode=mode, clip_sec=58.236)
    alone = draws(reel03_cues(with_pieces=False), mode=mode, clip_sec=58.236)
    assert res.draws == alone.draws  # the pieces change nothing
    assert [(d.id, d.text, d.first, d.stop) for d in res.draws] == [
        ("ocr49", "痛いんです", 1090, 1140),
        ("ocr50", "大腿骨が", 1094, 1140),
    ]
    assert ov._clear(res.draws[0].bounds, res.draws[1].bounds)
    assert [(s["id"], s["reason"], s["inside"]) for s in res.skipped] == [
        ("ocr51", "same_line", "ocr50"),
        ("ocr52", "same_line", "ocr50"),
    ]
    assert res.fixed_fallback == []


def test_an_untranslated_piece_of_a_line_is_not_a_text_to_stay_clear_of():
    line = [0.29, 0.45, 0.71, 0.506]
    piece = (0.5, 1.0, [0.3, 0.465, 0.41, 0.496], 2)
    res = draws([cue(1, line, text="大腿骨が", beside=[piece])])
    assert res.draws == draws([cue(1, line, text="大腿骨が")]).draws and res.skipped == []


def test_a_cue_that_only_the_fixed_position_cannot_fit_sends_the_clip_back_to_per_read(monkeypatch):
    real = ov._plan

    def no_fit(cues, **kw):
        result, got, missed = real(cues, **kw)
        if not kw["legacy"]:
            result.draws, got, missed = [], {}, {0}
        return result, got, missed

    monkeypatch.setattr(ov, "_plan", no_fit)
    res = draws([cue(1, (0.2, 0.3, 0.6, 0.34))])
    assert [d.id for d in res.draws] == ["ocr1"] and res.fixed_fallback == "clip"


def test_blur_mode_ignores_time_outside_the_emitted_slices():
    box = [0.2, 0.3, 0.5, 0.34]
    left = cue(1, box, text="左側", end=5.0, boxes=[(0.0, 4.0, box)])
    right = cue(2, box, text="右側", start=4.0, end=8.0)
    right["boxes"] = [(4.0, 8.0, box)]
    got = draws([left, right], mode="blur")

    assert not got.skipped
    assert [(d.id, d.first, d.stop) for d in got.draws] == [("ocr1", 0, 120), ("ocr2", 120, 240)]


def test_blur_mode_softens_only_the_frames_with_a_read():
    box = [0.2, 0.3, 0.5, 0.34]
    inside = cue(1, box, text="左側", start=0.0, end=8.0, boxes=[(2.0, 6.0, box)])
    [d] = draws([inside], mode="blur").draws
    assert (d.first, d.stop) == (60, 180) and d.blur["frames"] == [60, 180]
    outside = cue(1, box, text="左側", start=0.0, end=8.0, boxes=[(8.0, 10.0, box)])
    res = draws([outside], mode="blur")
    assert res.draws == [] and [(s["id"], s["reason"]) for s in res.skipped] == [("ocr1", "no_time")]


def test_nothing_is_drawn_after_the_last_frame_of_the_picture():
    res = draws([cue(1, (0.2, 0.62, 0.8, 0.67), start=0.0, end=3.0)], clip_sec=2.0)
    assert [(d.first, d.stop) for d in res.draws] == [(0, 60)]


# ---------- blur ----------


def test_plain_has_no_region_and_blur_has_the_padded_source_box():
    box = (0.2, 0.62, 0.8, 0.67)
    assert draws([cue(1, box)]).draws[0].region is None
    (d,) = draws([cue(1, box)], mode="blur").draws
    x, y, w, h = d.region
    left, top, right, bottom = ov.project(box, FULL)
    assert x <= left - ov.SOURCE_PAD + 1 and y <= top - ov.SOURCE_PAD + 1 and x + w >= right + ov.SOURCE_PAD - 1
    assert y + h >= bottom + ov.SOURCE_PAD - 1 and x % 2 == y % 2 == w % 2 == h % 2 == 0
    assert d.blur["frames"] == [0, 60] and d.blur["gate"] == "gte(n,0)*lt(n,60)" and d.blur["passes"] == 2
    assert d.anchor == draws([cue(1, box)]).draws[0].anchor  # the blur never moves the text


def test_the_source_rectangle_stops_in_the_middle_of_the_gap_to_a_neighbour():
    a, b = (0.2, 0.60, 0.8, 0.64), (0.2, 0.642, 0.8, 0.682)
    pa, pb = ov.project(a, FULL), ov.project(b, FULL)
    lone = ov.source_region(pa, FULL)
    shared = ov.source_region(pa, FULL, [pb])
    assert lone[1] + lone[3] >= pa[3] + ov.SOURCE_PAD - 1
    assert shared[1] + shared[3] <= (pa[3] + pb[1]) / 2 + 2  # even rounding may add a pixel
    assert ov.source_region((10, 1000, 100, 1040), BANDS) is not None
    assert ov.source_region((10, 10, 100, 40), BANDS) is None  # all in the title band


def test_blur_radii_are_bounded_by_the_region():
    assert ov.blur_radii(320, 64) == (10, 5) and ov.blur_radii(40, 8) == (4, 2)
    assert ov.blur_radii(300, 400) == (16, 8)


def test_equal_regions_share_a_crop_and_ranges_join():
    box = (0.2, 0.62, 0.8, 0.67)
    res = draws([cue(1, box, start=0.0, end=1.0), cue(2, box, start=1.0, end=2.0)], mode="blur")
    assert len(res.draws) == 2
    ((region, spans),) = ov.regions_of(res.draws)
    assert spans == [(0, 60)] and region == res.draws[0].region
    assert ov.gate([(0, 20), (40, 50)]) == "gte(n,0)*lt(n,20)+gte(n,40)*lt(n,50)"


def test_the_blur_graph_has_one_crop_from_the_clean_canvas_per_region():
    parts = ov.blur_graph("canvas", "blurred", [((380, 590, 320, 64), [(30, 60)]), ((100, 700, 200, 60), [(0, 20)])])
    assert parts[0] == "[canvas]split=3[base0][roi0][roi1]"
    assert "crop=320:64:380:590,boxblur=10:2:5:2:enable='gte(n,30)*lt(n,60)'" in parts[1]
    assert parts[2].startswith("[base0][soft0]overlay=x=380:y=590:enable=") and parts[2].endswith("[base1]")
    assert parts[-1].endswith("[blurred]") and ov.blur_graph("a", "b", []) == []


def test_without_blurs_the_video_graph_is_the_old_one():
    plain = ff.video_filter(FPS30, 0.5, "subs.ass", BANDS, "#000000", 3.0)
    assert plain == ff.video_filter(FPS30, 0.5, "subs.ass", BANDS, "#000000", 3.0, blurs=[])
    assert "boxblur" not in plain and "split" not in plain


def test_with_blurs_the_hold_comes_before_the_blur_and_the_corners_after():
    g = ff.video_filter(FPS30, 0.5, "subs.ass", BANDS, "#000000", 3.0, blurs=[((380, 590, 320, 64), [(30, 60)])])
    assert g.index("tpad=") < g.index("boxblur") < g.index("[corners]") < g.index("ass=subs.ass")
    assert g.count("tpad=") == 1
    flat = ff.video_filter(FPS30, 0.5, "subs.ass", BANDS, blurs=[((380, 590, 320, 64), [(30, 60)])])
    assert flat.index("tpad=") < flat.index("boxblur") < flat.index("ass=subs.ass") and "[base]" not in flat


needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


def _frames(graph: str, tmp_path, count: int) -> list[bytes]:
    """Luma planes of the first `count` frames of the graph on a synthetic high-frequency clip (without `ass`:
    libass is not needed to check pixels)."""
    script = tmp_path / "g.txt"
    script.write_text(graph.replace("ass=subs.ass,", ""))
    out = tmp_path / "out.raw"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=540x960:r=30:d=5"]
    cmd += ["-filter_complex_script", str(script), "-map", "[vout]", "-frames:v", str(count)]
    cmd += ["-pix_fmt", "gray", "-f", "rawvideo", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    raw = out.read_bytes()
    size = WIDTH * HEIGHT
    assert len(raw) == size * count
    return [raw[i * size : (i + 1) * size] for i in range(count)]


def _changed(a: bytes, b: bytes, region) -> tuple[int, int]:
    """(changed pixels inside the region, changed pixels outside it)."""
    x, y, w, h = region
    inside = outside = 0
    for row in range(HEIGHT):
        ra, rb = a[row * WIDTH : (row + 1) * WIDTH], b[row * WIDTH : (row + 1) * WIDTH]
        if ra == rb:
            continue
        for col in range(WIDTH):
            if ra[col] != rb[col]:
                if y <= row < y + h and x <= col < x + w:
                    inside += 1
                else:
                    outside += 1
    return inside, outside


@needs_ffmpeg
def test_blur_changes_only_its_region_and_only_in_its_frames(tmp_path):
    region = (380, 590, 320, 64)
    base = ff.video_filter(FPS30, 0, "subs.ass", BANDS)
    soft = ff.video_filter(FPS30, 0, "subs.ass", BANDS, blurs=[(region, [(30, 60)])])
    a, b = _frames(base, tmp_path, 62), _frames(soft, tmp_path, 62)
    for n in (0, 29, 60, 61):  # before and after the gate: the picture is untouched
        assert a[n] == b[n], n
    for n in (30, 45, 59):
        inside, outside = _changed(a[n], b[n], region)
        assert inside > 2000 and outside == 0, (n, inside, outside)


@needs_ffmpeg
def test_two_simultaneous_regions_and_the_hold_stay_clean(tmp_path):
    r1, r2 = (100, 400, 200, 60), (500, 900, 300, 80)
    base = ff.video_filter(FPS30, 0.5, "subs.ass", FULL, "#000000", 3.0)
    soft = ff.video_filter(FPS30, 0.5, "subs.ass", FULL, "#000000", 3.0, blurs=[(r1, [(10, 118)]), (r2, [(10, 118)])])
    a, b = _frames(base, tmp_path, 128), _frames(soft, tmp_path, 128)
    inside1, outside1 = _changed(a[60], b[60], r1)
    inside2, outside2 = _changed(a[60], b[60], r2)
    assert inside1 > 1000 and inside2 > 1000
    assert outside1 == inside2 and outside2 == inside1  # nothing changed outside the two regions
    assert a[125] == b[125]  # the held last frames show the clean picture


# ---------- the setting ----------


def test_the_mode_of_the_job_beats_the_class_and_blur_is_the_default():
    blur, plain = Edit(subtitles=SubtitleLook(burned_in_mode="blur")), Edit()
    plain_class = Edit(subtitles=SubtitleLook(burned_in_mode="plain"))
    assert burned_in_mode({}, plain) == ("blur", "default")
    assert burned_in_mode({}, plain_class) == ("plain", "class")  # an explicit class plain beats the default
    assert burned_in_mode({"captions": {"burned_in_mode": "blur"}}, plain_class) == ("blur", "job")
    assert burned_in_mode({}, blur) == ("blur", "class")
    assert burned_in_mode({"captions": {"burned_in_mode": "plain"}}, blur) == ("plain", "job")
    assert burned_in_mode({"captions": {"burned_in_mode": "blur"}}, plain) == ("blur", "job")
    assert burned_in_mode({"captions": {"burned_in_mode": None}}, blur) == ("blur", "class")
    with pytest.raises(RenderError) as e:
        burned_in_mode({"captions": {"burned_in_mode": "sharp"}}, plain)
    assert e.value.code == "bad_input"


def test_a_child_class_inherits_the_mode_and_null_restores_it():
    base = Edit(subtitles=SubtitleLook(burned_in_mode="blur"))
    assert Edit().over(base).subtitles.burned_in_mode == "blur"
    assert Edit(subtitles=SubtitleLook(burned_in_mode="plain")).over(base).subtitles.burned_in_mode == "plain"
    with pytest.raises(ValueError):
        SubtitleLook(burned_in_mode="sharp")


def test_the_request_takes_plain_blur_or_null_and_nothing_else():
    assert JobRequest().captions.burned_in_mode is None
    for good in ("plain", "blur", None):
        assert Captions(burned_in_mode=good).burned_in_mode == good
    for bad in ("sharp", True, 1, ""):
        with pytest.raises(ValueError):
            Captions(burned_in_mode=bad)


# ---------- picture movements near burned-in text ----------


def test_effects_that_move_the_picture_under_a_translation_are_left_out():
    look = fx.Settings(cut="zoom", punch=True, shake=True)
    plan = fx.Plan(cuts=(2.0, 6.0), punches=(1.0, 8.0), shakes=(4.0,), freezes=(5.0, 9.0))
    kept, left = fx.suppress(plan, look, [(0.9, 2.1), (4.1, 5.2)])
    assert kept.cuts == (6.0,) and kept.punches == (8.0,) and kept.shakes == () and kept.freezes == (9.0,)
    assert [x["effect"] for x in left] == ["zoom_cut", "punch_in", "shake", "freeze"]
    flash, left = fx.suppress(fx.Plan(cuts=(2.0,)), fx.Settings(cut="flash"), [(0.0, 9.0)])
    assert flash.cuts == (2.0,) and left == []  # a flash does not move anything
    assert fx.suppress(plan, look, [])[0] == plan


# ---------- colours ----------


def test_commentary_has_its_own_colours_apart_from_everything_else():
    got = commentary_colours()
    assert (got["ink"], got["key"], got["back"]) == ("#30105C", "#861244", "#FFDC4A") and got["reason"] == "default"
    back = _luminance(_rgb(got["back"]))
    assert round(_contrast(_luminance(_rgb(got["ink"])), back), 2) == 11.51
    assert round(_contrast(_luminance(_rgb(got["key"])), back), 2) == 7.14
    for other in ("#FFFFFF", "#FFF000", *SPEAKER_FILLS):
        assert math.dist(_rgb(got["back"]), _rgb(other)) > 25
    # A class whose speech colour is the gold gets the next set.
    fallback = commentary_colours(["#FFDC4A"])
    assert fallback["back"] == "#ACEFF7" and "colours in use" in fallback["reason"]
    assert commentary_colours(["#FFDC4A", "#ACEFF7"])["back"] == "#B5F0C0"
    crowded = commentary_colours(["#FFDC4A", "#ACEFF7", "#B5F0C0", "#FFC9A8"])
    assert "furthest" in crowded["reason"]


def test_every_commentary_set_reads_on_its_box():
    from lss.subs.ass import COMMENTARY_SETS

    for ink, key, back in COMMENTARY_SETS:
        lum = _luminance(_rgb(back))
        assert _contrast(_luminance(_rgb(ink)), lum) >= 7 and _contrast(_luminance(_rgb(key)), lum) >= 7


def test_commentary_is_ink_on_a_solid_box_in_every_style_file():
    for style in ("standard", "emphasis"):
        ass = build_ass(
            [], "ja", 5, style=style, captions=[{"start": 0, "end": 2, "text": "すごい", "kind": "narration"}]
        )
        rows = {r.split(",")[0][7:]: r.split(",") for r in ass.splitlines() if r.startswith("Style: ")}
        for name in ("Narration", "InnerVoice", "Emphasis", "Reaction", "Title1", "Title2"):
            r = rows[name]
            assert r[3:7] == ["&H005C1030", "&H005C1030", "&H004ADCFF", "&H004ADCFF"], (style, name)
            assert r[15] == "3" and r[16] == "9" and r[17] == "0"


def test_commentary_key_words_use_the_berry_and_never_the_old_colours():
    ass = build_ass(
        [], "ja", 5, title=["飼い主だった"], keywords=["だった"],
        captions=[{"start": 0, "end": 2, "text": "これはすごい", "kind": "narration"}],
    )  # fmt: skip
    events = ass.split("[Events]")[1]
    assert "&H441286&" in events and "&H4040FF&" not in events and "&H00F0FF&" not in events


def test_detected_voices_never_start_with_white():
    assert dialogue_colours(3, detected=True) == ["#69CEFF", "#FFAF86", "#70E4A0"]
    assert dialogue_colours(2, "emphasis", detected=True) == ["#FFF000", "#69CEFF"]  # yellow is a colour
    assert dialogue_colours(3) == ["#FFFFFF", "#69CEFF", "#FFAF86"]  # not detected: as before
    assert dialogue_colours(0, detected=True) == []
    assert dialogue_colours(2, look=SubtitleLook(primary="#202020"), detected=True) == ["#69CEFF", "#FFAF86"]
    assert dialogue_colours(2, look=SubtitleLook(primary="#C00000"), detected=True)[0] == "#C00000"


def test_the_colour_record_names_all_three_families():
    rec = colour_record({"P1": "#69CEFF"}, commentary_colours())
    assert rec["translation"] == {"fill": "#FFFFFF", "stroke": "#000000", "contrast": 21.0}
    assert rec["speech"]["people"] == {"P1": "#69CEFF"} and rec["commentary"]["contrast"]["ink"] >= 7


def test_the_class_editor_offers_inherit_plain_and_blur():
    from pathlib import Path

    static = Path(__file__).parents[1] / "src" / "lss" / "monitor" / "static"
    html, js = (static / "editor.html").read_text(), (static / "editor.js").read_text()
    assert 'id="f-burned"' in html and 'value="">Inherit' in html and 'value="blur"' in html and 'value="plain"' in html
    assert '"#f-burned": "edit.subtitles.burned_in_mode"' in js and 'sub.burned_in_mode ??= ""' in js


# ---------- speech on screen together: the later one goes right next to the earlier ----------


def speech(i, text, start, end, placement, box=(0.3, 0.6, 0.7, 0.65)):
    return {**cue(i, box, text, start, end), "placement": placement, "person": "A"}


def test_speech_that_overlaps_goes_directly_below_the_earlier_one_never_beside_it():
    one = speech(1, "外国語です", 0.0, 2.0, "s1")
    two = speech(2, "こんにちは世界", 1.0, 3.0, "s2")
    got = {d.placement: d for d in draws([one, two]).draws}
    first, later = got["s1"], got["s2"]
    assert not first.shifted and later.shifted
    assert first.anchor == (round(0.5 * WIDTH), 1200)  # the earlier one stays centred on its anchor
    assert later.anchor[0] == first.anchor[0]  # same column: not left or right
    assert later.bounds[1] >= first.bounds[3] + ov.GAP - 1e-6  # directly below, no overlap


def test_speech_that_does_not_overlap_in_time_stays_centred():
    got = {
        d.placement: d for d in draws([speech(1, "外国語です", 0.0, 1.0, "s1"), speech(2, "あ", 1.0, 2.0, "s2")]).draws
    }
    assert not got["s1"].shifted and not got["s2"].shifted and got["s2"].anchor[0] == round(0.5 * WIDTH)


def test_a_shifted_translation_goes_above_when_there_is_no_room_below():
    low = (0.3, 0.94, 0.7, 0.98)
    one = speech(1, "外国語です", 0.0, 2.0, "s1", low)
    two = speech(2, "こんにちは", 0.5, 2.0, "s2", low)
    got = {d.placement: d for d in draws([one, two]).draws}
    assert got["s2"].shifted and got["s2"].bounds[3] <= got["s1"].bounds[1] - ov.GAP + 1e-6
    assert got["s2"].anchor[0] == got["s1"].anchor[0]


@pytest.mark.parametrize("duration, shifted", [(2.0, False), (2.001, True)])
def test_restored_collision_uses_actual_voice_overlap(duration, shifted):
    one = speech(1, "外国語です", 0.0, 5.0, "s1")
    two = speech(2, "こんにちは", 1.0, 4.0, "s2")
    one.update(locked=True, voice_interval=[0.0, 1.0 + duration])
    two.update(locked=True, voice_interval=[1.0, 4.0])
    got = {d.placement: d for d in draws([one, two]).draws}
    assert got["s2"].shifted is shifted
    if shifted:
        assert got["s1"].end == 5.0
    else:
        assert got["s1"].end == 1.0
        assert got["s1"].stop == got["s2"].first


def test_restored_extension_alone_does_not_stack():
    one = speech(1, "外国語です", 0.0, 5.0, "s1")
    two = speech(2, "こんにちは", 1.0, 4.0, "s2")
    one.update(locked=True, voice_interval=[0.0, 0.3])
    two.update(locked=True, voice_interval=[1.0, 4.0])
    got = {d.placement: d for d in draws([one, two]).draws}
    assert got["s1"].end == 1.0 and not got["s2"].shifted


def test_restored_long_overlap_replaces_when_neither_vertical_stack_fits():
    box = (0.3, 0.48, 0.7, 0.52)
    one = speech(1, "外国語です", 0.0, 5.0, "s1", box)
    two = speech(2, "こんにちは", 1.0, 5.0, "s2", box)
    one.update(locked=True, voice_interval=[0.0, 5.0])
    two.update(locked=True, voice_interval=[1.0, 5.0])
    got = {d.placement: d for d in draws([one, two], layout=Layout(top=910, bottom=910)).draws}
    assert got["s1"].end == 1.0
    assert not got["s2"].shifted and got["s2"].anchor == got["s1"].anchor


def test_restored_minimum_tail_ends_at_independent_ocr_translation():
    one = speech(1, "外国語です", 0.0, 2.0, "s1")
    one.update(locked=True, voice_interval=[0.0, 0.3])
    independent = cue(2, (0.1, 0.2, 0.4, 0.25), "こんにちは", 0.5, 2.0)
    got = draws([one, independent]).draws
    first = next(d for d in got if d.placement == "s1")
    second = next(d for d in got if d.line == 2)
    assert first.end == second.start == 0.5
    assert first.stop == second.first


def test_blocked_restored_translation_replaces_at_its_own_anchor():
    one = speech(1, "外国語です", 0.0, 5.0, "s1", (0.30, 0.48, 0.70, 0.52))
    two = speech(2, "こんにちは", 1.0, 5.0, "s2", (0.32, 0.48, 0.72, 0.52))
    one.update(locked=True, voice_interval=[0.0, 5.0])
    two.update(locked=True, voice_interval=[1.0, 5.0])
    got = {d.placement: d for d in draws([one, two], layout=Layout(top=910, bottom=910)).draws}
    assert got["s1"].end == got["s2"].start == 1.0
    assert got["s1"].stop == got["s2"].first
    assert got["s2"].anchor[0] == round(0.52 * WIDTH)
    assert not got["s2"].shifted


# ---------- review 3 and the per-read fallback ----------


@pytest.mark.parametrize("mode", ["plain", "blur"])
def test_the_later_text_wraps_against_the_earlier_outline_before_it_is_dropped(mode):
    left = cue(
        1,
        (0.2, 0.3, 0.36, 0.33),
        "左側",
        0.0,
        8.0,
        boxes=[(0.0, 4.0, [0.2, 0.3, 0.36, 0.33]), (4.0, 8.0, [0.2, 0.27, 0.36, 0.3])],
    )
    right = cue(2, (0.37, 0.31, 0.47, 0.34), "東京から大阪まで", 4.0, 8.0)
    got = draws([left, right], mode=mode)
    assert not got.skipped and not got.fixed_fallback
    later = [d for d in got.draws if d.id == "ocr2"]
    assert later and len(later[0].rows) == 2
    for a in (d for d in got.draws if d.id == "ocr1"):
        for b in later:
            assert a.stop <= b.first or b.stop <= a.first or ov._clear(a.bounds, b.bounds, 0)


def test_texts_that_only_share_time_between_two_frames_do_not_limit_each_other():
    box = [0.2, 0.3, 0.5, 0.34]
    one = cue(1, box, "左側", 0.0, 4.02, beside=[(4.01, 8.0, box, 2)])
    two = cue(2, box, "右側", 4.01, 8.0, beside=[(0.0, 4.02, box, 1)])
    got = draws([one, two], mode="blur")
    assert not got.skipped and not got.fixed_fallback
    assert [(d.id, d.first, d.stop) for d in got.draws] == [("ocr1", 0, 121), ("ocr2", 121, 240)]


@pytest.mark.parametrize("mode", ["plain", "blur"])
def test_a_run_with_no_room_at_its_fixed_position_follows_each_box(mode):
    top, bottom = [0.2, 0.2, 0.6, 0.24], [0.2, 0.7, 0.6, 0.74]
    moving = cue(1, top, "左側", 0.0, 8.0, boxes=[(0.0, 4.0, top), (4.0, 8.0, bottom)],
                 beside=[(0.0, 8.0, [0.0, 0.45, 1.0, 0.49], None)])  # fmt: skip
    got = draws([moving], mode=mode)
    assert [(d.first, d.stop) for d in got.draws] == [(0, 120), (120, 240)]
    assert got.draws[0].anchor[1] < got.draws[1].anchor[1]
    assert not got.skipped
    assert got.fixed_fallback == [{"id": "ocr1", "line": 1, "start": 0.0, "end": 8.0, "reason": "no_fit"}]


def _outlines_ok(got) -> None:
    boxes = [(d, ov._around(d.anchor, *ov.extent(d.rows, d.px, JA))) for d in got.draws]
    for k, (d, a) in enumerate(boxes):
        assert a[0] >= 0 and a[1] >= 0 and a[2] <= 1080 and a[3] <= 1920, (d.key, a)
        for e, b in boxes[k + 1 :]:
            assert d.stop <= e.first or e.stop <= d.first or ov._clear(a, b, -1e-6), (d.key, e.key)


@pytest.mark.parametrize("mode", ["plain", "blur"])
def test_speech_moved_beside_a_left_edge_caption_stays_in_the_frame(mode):
    def locked(i, text, start, box, placement):
        c = speech(i, text, start, 5.0, placement, box)
        return {**c, "locked": True, "voice_interval": [start, 5.0]}

    right = [(1.0, 5.0, (0.68, 0.48, 0.78, 0.52)), (5.0, 9.0, (0.87, 0.48, 0.97, 0.52))]
    cues = [
        locked(1, "左側", 0.0, (0.05, 0.48, 0.15, 0.52), "s1"),
        locked(2, "東京から大阪まで", 1.0, (0.26, 0.48, 0.46, 0.52), "s2"),
        cue(3, right[0][2], "右側", 1.0, 9.0, boxes=right),
    ]
    got = draws(cues, layout=Layout(), mode=mode)
    assert any(d.line == 2 for d in got.draws)
    _outlines_ok(got)


def _seven_pairs():
    cues = []
    for k in range(7):
        t = 4.0 * k
        first = [(t, t + 2, (0.20, 0.30, 0.36, 0.33)), (t + 2, t + 4, (0.20, 0.27, 0.36, 0.30))]
        cues.append(cue(2 * k + 1, first[0][2], "左側", t, t + 4, boxes=first))
        cues.append(cue(2 * k + 2, (0.37, 0.31, 0.47, 0.34), "東京から大阪まで", t + 2, t + 4))
    return cues


@pytest.mark.parametrize("mode", ["plain", "blur"])
def test_an_overlap_left_after_the_retries_places_the_whole_clip_per_read(mode):
    got = draws(_seven_pairs(), layout=Layout(), mode=mode)
    assert got.fixed_fallback == "clip"
    assert got.fallback_reason.endswith("overlap")
    assert {d.line for d in got.draws} == set(range(1, 15))
    _outlines_ok(got)


def test_a_draw_that_fails_the_final_check_places_the_whole_clip_per_read(monkeypatch):
    monkeypatch.setattr(ov, "_fault", lambda draws, font: "forced")
    got = draws([cue(1, (0.2, 0.3, 0.8, 0.35))])
    assert (got.fixed_fallback, got.fallback_reason) == ("clip", "forced")
    assert [d.line for d in got.draws] == [1]
