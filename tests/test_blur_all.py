"""Blur mode softens every line the OCR stored, for its whole time, with no exceptions (docs/ocr.md)."""

from __future__ import annotations

from fractions import Fraction

from lss.qa.content import check_overlay
from lss.render import ffmpeg as ff
from lss.subs import overlay as ov
from lss.subs.ass import Layout

MEDIA = ff.Media(4.0, Fraction(30), False, 1080, 1920)


def block(i, box, start=0.0, end=2.0, text="x", frames=None):
    return {"id": i, "start": start, "end": end, "box": box, "text": text, "frames": frames or []}


def test_every_stored_line_is_softened_for_its_whole_time_whatever_it_says():
    ocr = {
        "blocks": [
            block(0, [0.1, 0.1, 0.5, 0.15], text="@handle"),
            block(1, [0.1, 0.3, 0.5, 0.35], start=1.0, end=2.5, text="https://example.com"),
            block(2, [0.0, 0.9, 0.2, 0.99], text="こんにちは"),  # corner mark, output-language text
            block(3, [0.1, 0.5, 0.5, 0.55], start=0.0, end=0.1),  # shorter than a draw would need
        ]
    }
    plan = ov.plan_blur(ocr, None, MEDIA, Layout())
    assert plan.stored == 4 and {x["id"] for x in plan.lines} == {0, 1, 2, 3} and plan.skipped == []
    assert plan.record()["exceptions"] == [] and plan.record()["blurred_lines"] == 4
    by_id = {x["id"]: (x["first"], x["stop"]) for x in plan.lines}
    assert by_id == {0: (0, 60), 1: (30, 75), 2: (0, 60), 3: (0, 3)}
    for line in plan.lines:  # each line sits inside a rectangle that is on for all its frames
        assert any(
            r[0] <= line["region"][0] and r[0] + r[2] >= line["region"][0] + line["region"][2]
            and any(a <= line["first"] and line["stop"] <= b for a, b in spans)
            for r, spans in plan.regions
        )  # fmt: skip


def test_a_box_that_moves_gets_a_rectangle_for_each_position_and_stops_with_the_clip():
    frames = [{"t": 0.0, "box": [0.1, 0.1, 0.5, 0.15]}, {"t": 1.0, "box": [0.1, 0.2, 0.5, 0.25]}]
    plan = ov.plan_blur({"blocks": [block(0, [0.1, 0.1, 0.5, 0.25], end=9.0, frames=frames)]}, None, MEDIA, Layout())
    assert [(x["first"], x["stop"]) for x in plan.lines] == [(0, 30), (30, 120)]  # 4 s clip = 120 frames


def test_anchors_are_the_centres_the_translation_is_drawn_on_and_a_joined_caption_has_its_own():
    box = [0.2, 0.62, 0.8, 0.67]
    rows = [block(3, [0.2, 0.62, 0.8, 0.645]), block(4, [0.3, 0.645, 0.7, 0.67])]
    cues = {"burned_in": [{"id": 3, "box": box, "start": 0.0, "end": 2.0, "rows": [{"id": 3}, {"id": 4}],
                           "slices": [{"start": 0.0, "end": 2.0, "boxes": [r["box"] for r in rows]}]}]}  # fmt: skip
    plan = ov.plan_blur({"blocks": rows}, cues, MEDIA, Layout())
    cx, cy = ov.centre(ov.project(rows[0]["box"], Layout(), (1080, 1920)))
    assert plan.lines[0]["anchor"] == [round(cx), round(cy)]
    [group] = plan.groups
    assert group["ids"] == [3, 4] and group["anchor"] == [540, round(0.645 * 1920)]
    colours = {m["colour"] for m in plan.markers()}
    assert colours == {"00FFFF", "FF00FF"}
    assert [a["kind"] for a in plan.anchor_record()["anchors"]] == ["line", "line", "group"]


def test_too_many_rectangles_are_reused_by_later_lines_that_fit():
    ocr = {"blocks": [block(i, [0.1, 0.3, 0.5, 0.35], start=i * 0.05, end=i * 0.05 + 0.05) for i in range(70)]}
    for i, b in enumerate(ocr["blocks"]):  # 70 slightly different rectangles, one after another
        b["box"] = [0.1 + i * 0.0001, 0.3, 0.5, 0.35]
    plan = ov.plan_blur(ocr, None, MEDIA, Layout())
    assert len(plan.regions) <= ov.MAX_REGIONS and len(plan.lines) == 70


def test_markers_are_crosses_on_exactly_their_frames_and_the_graph_without_subtitles_has_no_ass():
    g = ff.video_filter(
        Fraction(30), 0, None, Layout(), markers=[{"x": 540, "y": 960, "first": 5, "stop": 9, "colour": "00FFFF"}]
    )
    assert g.count("drawbox") == 4 and "gte(n,5)*lt(n,9)" in g and "ass=" not in g and "color=0x00FFFF" in g


def test_qa_fails_a_line_left_unsoftened_and_plain_mode_with_blur():
    line = {"id": 7, "first": 0, "stop": 60, "region": [100, 100, 200, 60]}
    ok = {"overlay": {"mode": "blur", "draws": [], "blur_plan": {"lines": [line], "regions": [
        {"region": [96, 96, 208, 68], "spans": [[0, 60]]}]}}}  # fmt: skip
    assert check_overlay(ok) == []
    short = {"overlay": {"mode": "blur", "draws": [], "blur_plan": {"lines": [line], "regions": [
        {"region": [96, 96, 208, 68], "spans": [[0, 59]]}]}}}  # fmt: skip
    [found] = check_overlay(short)
    assert found["check"] == "overlay_blur" and found["cause"] == "code" and found["severity"] == "fail"
    plain = {
        "overlay": {"mode": "plain", "draws": [], "blur_plan": {"lines": [], "regions": [{"region": [0, 0, 2, 2]}]}}
    }
    assert [f["check"] for f in check_overlay(plain)] == ["overlay_blur"]


# Reel 02: one printed title read in six stretches (ocr blocks 2-7); the last read equals the second.
REEL02 = [
    (2, 7.433, 18.3, [0.1833, 0.1292, 0.687, 0.1667]),
    (3, 18.3, 20.3, [0.1815, 0.1292, 0.7185, 0.1677]),
    (4, 20.3, 20.7, [0.1778, 0.1271, 0.5296, 0.1688]),
    (5, 20.7, 20.8, [0.1796, 0.126, 0.5074, 0.1688]),
    (6, 20.8, 21.2, [0.1944, 0.1281, 0.5185, 0.1677]),
    (7, 21.2, 22.8, [0.1815, 0.1292, 0.7185, 0.1677]),
]


def test_a_title_read_in_six_stretches_is_softened_where_each_read_was_including_the_return():
    ocr = {"blocks": [block(i, box, a, b, frames=[{"t": a, "box": box}]) for i, a, b, box in REEL02]}
    plan = ov.plan_blur(ocr, None, ff.Media(30.0, Fraction(30), False, 1080, 1920), Layout())
    assert plan.skipped == []
    assert [(x["id"], x["first"], x["stop"], x["region"]) for x in plan.lines] == [
        (2, 223, 549, [192, 244, 554, 82]),
        (3, 549, 609, [192, 244, 588, 82]),
        (4, 609, 621, [188, 240, 388, 90]),
        (5, 621, 624, [188, 236, 364, 94]),
        (6, 624, 636, [204, 240, 360, 86]),
        (7, 636, 684, [192, 244, 588, 82]),  # the return: the rectangle of the second read again
    ]
    assert plan.regions == [
        ((192, 244, 554, 82), [(223, 549)]),
        ((192, 244, 588, 82), [(549, 609), (636, 684)]),
        ((188, 240, 388, 90), [(609, 621)]),
        ((188, 236, 364, 94), [(621, 624)]),
        ((204, 240, 360, 86), [(624, 636)]),
    ]
