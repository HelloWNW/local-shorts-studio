"""Edit effects: when cuts, punch-ins, shakes and freezes happen, their ffmpeg filters, the text animation in the ASS,
and captions that keep off the subject and off burned-in subtitles."""

import math
import re
import shutil
import subprocess
from fractions import Fraction

import pytest

from lss.classes.model import Edit, Effects, VideoClass
from lss.classes.store import builtin_cats
from lss.render import effects as fx
from lss.render import ffmpeg as ff
from lss.subs import animate
from lss.subs.ass import Box, Layout, build_ass, choose_y
from lss.subs.burned import on_screen, plan, subject_zones, translated, zones

BANDS = Layout(top=250, bottom=90)
ALL = Effects.model_validate(
    {"cut": "flash", "punch_in": {"on": True, "scale": 1.15, "at": "keywords"}, "text": "karaoke",
     "keywords": "colour_scale", "title": "pop", "shake": True}
)  # fmt: skip


def evaluate(expr, t):
    """An ffmpeg expression of t in Python (the functions the effects use)."""
    names = {
        "t": t,
        "PI": math.pi,
        "min": min,
        "max": max,
        "sin": math.sin,
        "cos": math.cos,
        "clip": lambda x, a, b: max(a, min(b, x)),
        "gte": lambda a, b: float(a >= b),
        "lt": lambda a, b: float(a < b),
        "trunc": math.trunc,
    }
    return eval(expr, names)  # noqa: S307


# --- the class field -----------------------------------------------------------------------------------------------


def test_settings_default_to_the_look_before_effects():
    assert fx.Settings.of(None) == fx.Settings.of(Effects()) == fx.Settings()
    assert fx.Settings.of(builtin_cats().edit.effects) == fx.Settings()  # cats stays as it was
    s = fx.Settings.of(ALL)
    assert (s.cut, s.punch, s.punch_scale, s.punch_at, s.text, s.shake) == (
        "flash", True, 1.15, "keywords", "karaoke", True
    )  # fmt: skip
    assert fx.Settings.of(Effects.model_validate({"punch_in": {"on": True}})).punch_scale == 1.1


def test_effects_are_checked_and_merged_over_cats():
    with pytest.raises(ValueError):
        Effects.model_validate({"cut": "explode"})
    with pytest.raises(ValueError):
        Effects.model_validate({"punch_in": {"scale": 1.5}})
    mine = Edit.model_validate({"effects": {"text": "pop"}}).over(builtin_cats().edit)
    assert (mine.effects.text, mine.effects.cut, mine.effects.punch_in.on) == ("pop", "none", False)
    VideoClass.model_validate({"id": "cars", "name": "Cars", "fit": {"description": "Cars."}, "edit": {"effects": {}}})


# --- when ----------------------------------------------------------------------------------------------------------


def test_cut_times():
    assert fx.cut_times([0.1, 3.0, 3.5, 6.0, 9.9], 2.2, 10.0) == [2.2, 3.5, 6.0]  # edges and close ones dropped
    assert fx.cut_times([], None, 10.0) == []
    assert len(fx.cut_times([i * 1.5 for i in range(1, 40)], None, 60.0)) == fx.MAX_CUTS


def test_scene_starts_and_log():
    record = {"trajectory": {"scenes": [{"start": 0, "end": 2}, {"start": 2.0, "end": 5}, {"start": 5.5, "end": 9}]}}
    assert fx.scene_starts(record) == [2.0, 5.5] and fx.scene_starts({}) == [] and fx.scene_starts(None) == []
    log = "[Parsed_showinfo_2] n:0 pts:180 pts_time:6.0 duration:1\n[Parsed_showinfo_2] n:1 pts:300 pts_time:10.033"
    assert fx.parse_scene_log(log) == [6.0, 10.033]


def test_punch_times_by_mode():
    caps = [
        {"start": 1.0, "end": 2, "text": "WOW", "kind": "emphasis"},
        {"start": 1.5, "end": 3, "text": "a Fractal again", "kind": "narration"},
        {"start": 4.0, "end": 5, "text": "nothing here", "kind": "narration"},
        {"start": 6.0, "end": 7, "text": "fractal!", "kind": "narration"},
        {"start": 6.5, "end": 7, "text": "WOW", "kind": "emphasis"},
    ]
    s = fx.Settings(punch=True)
    assert fx.punch_times(s, 10, captions=caps) == [1.0, 6.5]
    s = fx.Settings(punch=True, punch_at="keywords")
    assert fx.punch_times(s, 10, captions=caps, keywords=["fractal"]) == [1.5, 6.0]
    s = fx.Settings(punch=True, punch_at="sfx", cut="zoom")
    sfx = [("pop", 2.0), ("transition", 4.0), ("surprise", 5.2), ("funny", 5.9), ("pop", 9.9)]
    assert fx.punch_times(s, 10, sfx=sfx, cuts=[5.0]) == [2.0, 5.9]  # 5.2 is on a zooming cut; 9.9 too late
    assert fx.punch_times(fx.Settings(), 10, captions=caps) == []


def test_sound_effects_move_onto_cuts_and_punch_ins_only_when_close():
    events = [
        {"time_sec": 2.2, "category": "transition"},
        {"time_sec": 5.0, "category": "transition"},
        {"time_sec": 6.75, "category": "pop"},
        {"time_sec": 8.1, "tag": "record-scratch"},  # a script from before categories: surprise
        {"time_sec": 9.0, "category": "funny"},
    ]
    out = fx.align_sfx(events, cuts=[2.0, 6.0], punches=[7.0, 8.3, 9.1])
    assert [e["time_sec"] for e in out] == [2.0, 5.0, 7.0, 8.3, 9.0]
    assert out[3]["tag"] == "record-scratch" and len(out) == len(events)  # nothing added or dropped


def test_shakes_and_freezes():
    chosen = [("surprise", 3.0), ("pop", 4.0), ("surprise", 8.0)]
    assert fx.shake_times(fx.Settings(shake=True), chosen) == [3.0, 8.0]
    assert fx.shake_times(fx.Settings(), chosen) == []
    caps = [{"start": t, "end": t + 1, "text": "ha", "kind": "reaction"} for t in (0.2, 3.0, 3.8, 6.0, 9.8)]
    assert fx.freeze_times(fx.Settings(cut="freeze"), caps, 2.0, 10.0) == [2.0, 3.8, 6.0]  # 3.0 too close
    assert fx.freeze_times(fx.Settings(cut="flash"), caps, 2.0, 10.0) == []


# --- ffmpeg ----------------------------------------------------------------------------------------------------------


def test_zoom_expression_values():
    s = fx.Settings(cut="zoom", punch=True, punch_scale=1.2, shake=True)
    expr = fx.zoom_expression(fx.Plan(cuts=(2.0,), punches=(5.0,), shakes=(8.0,)), s)

    def z(t):
        return evaluate(expr, t)

    assert z(0) == z(4.9) == z(7) == z(9) == 1
    assert z(2.0) == pytest.approx(1.15) and z(2.35) == pytest.approx(1)  # the new shot settles
    assert z(5.25) == pytest.approx(1.2) and 1 < z(5.1) < 1.2 and 1 < z(5.5) < 1.2 and z(5.65) == pytest.approx(1)
    assert z(8.1) == pytest.approx(1.04)
    assert fx.zoom_expression(fx.Plan(), s) is None


def test_offsets_slide_and_shake_inside_their_windows():
    s = fx.Settings(cut="whip", shake=True)
    dx, dy = fx.offset_expressions(fx.Plan(cuts=(3.0,), shakes=(6.0,)), s)
    assert evaluate(dx, 2.89) == pytest.approx(45.8, abs=0.5) and evaluate(dx, 3.11) == pytest.approx(-45.8, abs=0.5)
    assert evaluate(dx, 1) == evaluate(dx, 7) == evaluate(dy, 1) == 0
    assert abs(evaluate(dx, 6.05)) <= fx.SHAKE_PX and evaluate(dy, 6.0) == pytest.approx(8)
    assert fx.offset_expressions(fx.Plan(), fx.Settings()) == ("0", "0")


@pytest.mark.parametrize(
    ("cut", "wanted"),
    [("flash", ["drawbox"] * 3), ("whip", ["scale", "crop", "avgblur"]), ("zoom", ["scale", "crop"]), ("none", [])],
)
def test_picture_filters_per_cut(cut, wanted):
    out = fx.picture_filters(fx.Plan(cuts=(2.0, 5.0)), fx.Settings(cut=cut), 1080, 1580)
    assert [f.split("=")[0] for f in out] == wanted
    if cut == "flash":
        assert "color=white@0.85" in out[0] and "gte(t,2.000)*lt(t,2.050)+gte(t,5.000)*lt(t,5.050)" in out[0]
    if out and out[0].startswith("scale"):
        assert out[0].endswith(":eval=frame") and out[1].startswith("crop=1080:1580:x='(iw-1080)/2+")


def test_nothing_moves_without_effects():
    assert fx.picture_filters(fx.Plan(cuts=(2.0,)), fx.Settings(), 1080, 1920) == []
    assert ff.video_filter(Fraction(30), 0, "subs.ass", Layout()) == ff.video_filter(
        Fraction(30), 0, "subs.ass", Layout(), picture=[], freeze=[]
    )


def test_video_filter_with_effects():
    picture = fx.picture_filters(fx.Plan(punches=(1.0,)), fx.Settings(punch=True), 1080, 1580)
    freeze = fx.freeze_graph([2.0, 5.0], Fraction(30), "fps", "frozen")
    assert len(freeze) == 1 and "split" not in freeze[0] and "freezeframes" not in freeze[0]
    assert freeze[0].startswith("[fps]loop=loop=14:size=1:start=61,") and freeze[0].endswith("[frozen]")
    g = ff.video_filter(Fraction(30), 1.0, "subs.ass", BANDS, picture=picture, freeze=freeze)
    parts = g.split(";")
    assert parts[0] == "[0:v:0]fps=30/1[fps]" and parts[1] == freeze[0]
    main = parts[-1]
    assert main.startswith("[frozen]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1580,scale=w=")
    assert main.index("eval=frame") < main.index("setsar=1") < main.index("pad=") < main.index("ass=subs.ass")
    rounded = ff.video_filter(Fraction(30), 0, "subs.ass", BANDS, "#000000", 10, picture=picture, freeze=freeze)
    assert "[frozen]scale=" in rounded and rounded.count("[base]") == 2


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
@pytest.mark.parametrize("fps", [Fraction(30), Fraction(30000, 1001)])
def test_freezes_preserve_frame_count_hashes_and_timestamps(fps):
    def frames(graph):
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=duration=22.9:size=96x144:rate={fps}",
            "-filter_complex",
            graph,
            "-map",
            "[out]",
            "-fps_mode",
            "passthrough",
            "-f",
            "framemd5",
            "-",
        ]
        output = subprocess.check_output(cmd, text=True, timeout=15)
        rows = [line.split(",") for line in output.splitlines() if line and not line.startswith("#")]
        return [(int(r[2]), r[-1]) for r in rows]

    times = (1.5, 21.0)
    expected = frames("[0:v]null[out]")
    assert len(expected) == 687
    for t in times:
        first = round(t * fps)
        for i in range(first, first + round(fx.FREEZE_SEC * fps)):
            expected[i] = (expected[i][0], expected[first][1])
    assert frames(";".join(fx.freeze_graph(times, fps, "0:v", "out"))) == expected


def test_freezes_without_times_or_at_low_fps():
    assert fx.freeze_graph([], Fraction(30), "fps", "frozen") == []
    assert fx.freeze_graph([2.0], Fraction(2), "fps", "frozen") == ["[fps]null[frozen]"]


def test_plans_are_the_same_every_time():
    def plan():
        s = fx.Settings.of(ALL)
        caps = [{"start": 1.0, "end": 2, "text": "fractal", "kind": "narration"}]
        cuts = fx.cut_times([4.0], 2.0, 10)
        p = fx.Plan(tuple(cuts), tuple(fx.punch_times(s, 10, captions=caps, keywords=["fractal"], cuts=cuts)))
        return fx.picture_filters(p, s, 1080, 1580)

    assert plan() == plan()


# --- text animation --------------------------------------------------------------------------------------------------

CUES = [{"start": 1.0, "end": 3.0, "text": "Look at that"}]
CAPS = [
    {"start": 0.0, "end": 2.0, "text": "This fractal is wild", "kind": "narration"},
    {"start": 3.0, "end": 4.0, "text": "WOW", "kind": "emphasis"},
    {"start": 5.0, "end": 6.0, "text": "so smooth", "kind": "reaction"},
]


def rows(ass, style):
    return [r.split(",", 9)[9] for r in ass.splitlines() if r.startswith("Dialogue:") and r.split(",")[3] == style]


def test_defaults_give_the_same_ass_as_before():
    plain = build_ass(CUES, "en", 8, captions=CAPS, title=["A", "B"], keywords=["fractal"])
    assert plain == build_ass(
        CUES, "en", 8, captions=CAPS, title=["A", "B"], keywords=["fractal"], text_fx="none", keyword_fx="colour"
    )
    assert "\\move" not in plain and "\\k" not in plain and "\\fad" not in plain


@pytest.mark.parametrize(
    ("effect", "tag"),
    [("pop", r"\fscx80\fscy80\t(0,100,"), ("bounce", r"\move(540,"), ("slide", r"\fad(220,0)")],
)
def test_caption_entries(effect, tag):
    ass = build_ass(CUES, "en", 8, captions=CAPS, keywords=["fractal"], text_fx=effect)
    for style in ("Dialogue", "Narration", "Reaction"):
        (text,) = rows(ass, style)
        assert tag in text, style
    (emphasis,) = rows(ass, "Emphasis")
    assert r"\fscx40\fscy40" in emphasis  # emphasis always pops as before
    (narration,) = rows(ass, "Narration")
    assert "fractal" in narration and r"\1c" in narration


def test_karaoke_lights_the_words_one_by_one():
    ass = build_ass(CUES, "en", 8, captions=CAPS, keywords=["fractal"], text_fx="karaoke")
    (narration,) = rows(ass, "Narration")
    ks = [int(k) for k in re.findall(r"\\k(\d+)", narration)]
    assert len(ks) == 4 and sum(ks) == round(2.0 * animate.KARAOKE_SHARE * 100)
    assert r"\2c&H5C1030&" in narration and r"\pos(" in narration  # ink of the commentary box
    (reaction,) = rows(ass, "Reaction")
    assert r"\fscx80" in reaction and r"\k" not in reaction  # other captions pop


def test_karaoke_units_in_japanese():
    assert animate.units("この子、天才すぎるでしょ") == ["この", "子、", "天才すぎる", "でしょ"]
    assert animate.units("so smooth!") == ["so ", "smooth!"]


def test_keywords_bounce_bigger_and_the_rest_comes_back():
    ass = build_ass(CUES, "en", 8, captions=CAPS, keywords=["fractal"], text_fx="pop", keyword_fx="colour_scale")
    (narration,) = rows(ass, "Narration")
    kw = animate.keyword_scale()
    assert kw == r"\fscx101\fscy101\t(0,120,\fscx118\fscy118)\t(120,220,\fscx112\fscy112)"  # 90 -> 105 -> 100 %
    assert f"{kw}}}fractal{{\\c{animate.line_scale('pop')}}}" in narration


def test_title_entries():
    for effect, tag in (("slide", r"\move(540,"), ("pop", r"\fscx40")):
        ass = build_ass([], "en", 8, title=["One", "Two"], title_fx=effect)
        one, two = rows(ass, "Title1") + rows(ass, "Title2")
        assert tag in one and tag in two
    assert r"\t(120,270," in rows(build_ass([], "en", 8, title=["A", "B"], title_fx="pop"), "Title2")[0]


def test_text_is_still_escaped():
    caps = [{"start": 0, "end": 2, "text": r"{\pos(1,1)}evil", "kind": "narration"}]
    ass = build_ass([], "en", 3, captions=caps, text_fx="karaoke", keyword_fx="colour_scale")
    assert r"{\pos(1,1)}" not in ass


def test_no_third_layer_of_text():
    caps = [
        {"start": 1.0, "end": 3.0, "text": "our voice", "kind": "narration"},
        {"start": 1.5, "end": 2.5, "text": "lol", "kind": "reaction"},  # dialogue and narration: dropped
        {"start": 5.0, "end": 6.0, "text": "nice", "kind": "reaction"},  # alone: kept
    ]
    ass = build_ass(CUES, "en", 8, captions=caps)
    assert [t.rsplit("}", 1)[-1] for t in rows(ass, "Reaction")] == ["nice"]


# --- placement -------------------------------------------------------------------------------------------------------

SCENE = {
    "frames": [{"t": 1.0}, {"t": 5.0}],
    "subjects": [
        {"t": 1.0, "left": 0.2, "top": 0.55, "right": 0.8, "bottom": 0.95},
        {"t": 5.0, "left": 0.2, "top": 0.1, "right": 0.8, "bottom": 0.4},
    ],
}


def ocr_block(text, start, end, box, kind="subtitle", moves=()):
    """An ocr.json block seen every 0.2 s; `moves` = (from t, box) where the box moves to."""
    frames, t = [], start + 0.1
    while t < end:
        here = next((b for at, b in reversed(moves) if t >= at), box)
        frames.append({"t": round(t, 3), "box": list(here)})
        t += 0.2
    from lss.ocr.track import lang_of

    script, lang = lang_of(text)
    return {"start": start, "end": end, "text": text, "kind": kind, "box": list(box), "lines": 1, "frames": frames,
            "script": script, "lang": lang}  # fmt: skip


OCR = {
    "blocks": [
        ocr_block("foreign words", 0.0, 6.0, (0.2, 0.62, 0.8, 0.67), moves=[(3.0, (0.2, 0.52, 0.8, 0.57))]),
        ocr_block("猫です", 2.0, 4.0, (0.3, 0.2, 0.7, 0.25)),  # the viewer of ja reads it
        ocr_block("STOP", 0.0, 6.0, (0.05, 0.4, 0.2, 0.45), kind="scene"),  # a sign
    ]
}


def test_subject_zones():
    zones = subject_zones(SCENE, BANDS)
    assert [(a, b) for a, b, _ in zones] == [(0.0, 3.0), (3.0, math.inf)]
    assert zones[0][2] == (BANDS.y(0.55), BANDS.y(0.95))
    assert subject_zones({}, BANDS) == []


def test_captions_keep_off_the_subject():
    subjects = subject_zones(SCENE, Layout())
    y = choose_y(1330, [Box(1.0, 2.0, 100)], [], [], Layout(), subjects)
    low, high = subjects[0][2]
    assert not low - 50 < y < high + 50  # its box would overlap the cat
    assert choose_y(1330, [Box(1.0, 2.0, 100)], [], [], Layout()) == 1356  # no subject: the lower edge zone


def test_only_overlay_text_the_viewer_cannot_read_is_translated():
    entries = plan(OCR, "ja", "en")
    assert [(e["source_text"], e["action"], e["source_lang"]) for e in entries] == [
        ("foreign words", "translate", "en"),
        ("猫です", "keep", "ja"),
        ("STOP", "translate", "en"),
    ]
    assert [e["action"] for e in plan(OCR, "en")] == ["keep", "translate", "keep"]
    done = translated(entries, ["外国語", "止まれ"])
    assert done[0]["text"] == "外国語" and done[1]["text"] is None
    assert translated(entries, ["Foreign Words", "STOP"])[0]["action"] == "keep"  # nothing to translate: left as it is


def test_burned_in_text_is_kept_clear_of_for_its_time_and_place():
    entries = translated(plan(OCR, "ja"), ["外国語", "STOP"])
    first, second, kept, sign = zones(entries, None, BANDS)
    assert sign[:2] == (0, 6)
    # moved at 3 s: the new place is avoided from halfway between the two samples
    assert (first[0], first[1], second[0], second[1]) == (0.0, 3.0, 3.0, 6.0)
    assert first[2] == (BANDS.y(0.608), BANDS.y(0.682)) and second[2] == (BANDS.y(0.508), BANDS.y(0.582))
    assert kept[:2] == (2.0, 4.0) and kept[2][0] < BANDS.y(0.2) and kept[2][1] > BANDS.y(0.25)
    growing = {"start": 1.0, "end": 2.0, "action": "keep", "box": [0.2, 0.6, 0.8, 0.65], "frames": [
        {"t": 1.1, "box": [0.2, 0.6, 0.4, 0.65]}, {"t": 1.3, "box": [0.2, 0.55, 0.6, 0.65]},
        {"t": 1.5, "box": [0.2, 0.6, 0.59, 0.65]}, {"t": 1.7, "box": [0.2, 0.5, 0.8, 0.65]}]}  # fmt: skip
    # a caption that grows (here upward): each new line takes effect halfway between frames
    assert [(a, b) for a, b, _ in zones([growing], None, BANDS)] == [(1.0, 1.2), (1.2, 1.6), (1.6, 2.0)]
    rough = {"burned_in_text": {"present": True, "region": "bottom", "blocks": [{"text": "x", "y": 0.8}]}}
    assert zones(None, rough, BANDS) == [(0.0, math.inf, (BANDS.y(0.745), BANDS.y(0.92)))]  # older jobs
    assert zones([], rough, BANDS) == []


def test_the_translation_is_a_caption_for_the_same_time():
    entries = translated(plan(OCR, "ja"), ["外国語です", "STOP"])
    # As long as the original is there: it is drawn over it, so it may not leave first.
    assert on_screen(entries, "ja", 8) == [
        {
            "start": 0.0,
            "end": 6.0,
            "text": "外国語です",
            "source_text": "foreign words",
            "source": "overlay",
            "id": None,
            "state": 0.0,
            "boxes": [(0.0, 3.1, [0.2, 0.62, 0.8, 0.67]), (3.1, 6.0, [0.2, 0.52, 0.8, 0.57])],
        }
    ]
    assert on_screen(entries, "ja", 1.2)[0]["end"] == 1.2 and on_screen(None, "ja", 8) == []
    assert on_screen(plan(OCR, "ja"), "ja", 8) == []  # not translated yet
    long = on_screen(
        translated(plan(OCR, "ja"), ["とても長い翻訳の文章がここに入っていて一行には収まりませんのでわけます", "STOP"]),
        "ja",
        8,
    )
    assert len(long) >= 2 and long[0]["start"] == 0.0 and long[-1]["end"] == 6.0  # the original's time


def sec(stamp):
    h, m, s = stamp.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def test_our_texts_keep_clear_of_the_burned_in_text():
    entries = translated(plan(OCR, "ja"), ["外国語です", "STOP"])
    found = zones(entries, None, BANDS)
    shown = sorted([*CUES, *on_screen(entries, "ja", 8)], key=lambda c: c["start"])
    ass = build_ass(shown, "ja", 8, layout=BANDS, captions=CAPS, zones=found)
    spans = [r.split(",")[1:4] for r in ass.splitlines() if "外国語です" in r]
    assert spans == [["0:00:00.00", "0:00:06.00", "Replacement"]]  # one run: one draw, one place
    assert len({re.search(r"\\pos\(\d+,\d+\)", r)[0] for r in ass.splitlines() if "外国語です" in r}) == 1
    assert "\\N" not in "".join(r for r in ass.splitlines() if "外国語です" in r)
    for row in ass.splitlines():
        fields = row.split(",", 9)
        if not row.startswith("Dialogue:") or fields[3] not in ("Dialogue", "Narration", "Reaction"):
            continue
        ty = int(re.search(r"\\pos\(\d+,(\d+)\)", fields[9])[1])
        a, b = sec(fields[1]), sec(fields[2])
        assert all(not z0 - 40 < ty < z1 + 40 for s, e, (z0, z1) in found if s < b and e > a), row


def test_no_blur_in_the_video_graph():
    g = ff.video_filter(Fraction(30), 0, "subs.ass", BANDS)
    assert g.startswith("[0:v:0]fps=30/1,scale=") and "boxblur" not in g and "alphamerge" not in g
