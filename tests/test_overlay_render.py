"""The render stage with burned-in text: the same draws in the ASS file, the ffmpeg graph and render.json.

ffmpeg is replaced by a recorder, so these run without libass or a GPU; the pixels are checked in test_overlay.py."""

from __future__ import annotations

import contextlib
import json
from fractions import Fraction
from pathlib import Path

import pytest

from lss.render import encoder as enc
from lss.render import ffmpeg as ff
from lss.render import run_render
from lss.render.stage import RenderError

BOX = [0.2, 0.62, 0.8, 0.67]
LOW = [0.2, 0.67, 0.8, 0.71]


def entry(i, source, box, text, start=0.0, end=2.0, **more):
    frames = [{"t": start, "box": box}, {"t": end - 0.1, "box": box}]
    return {"id": i, "start": start, "end": end, "kind": "subtitle", "source_text": source, "text": text,
            "action": "translate", "source_lang": None, "lines": 1, "line_height": 0.05, "box": box,
            "frames": frames, **more}  # fmt: skip


class JobDir(type(Path())):
    """The job folder; `rec` is what the fake ffmpeg saw."""


class Recorder:
    def __init__(self, tmp: Path):
        self.graphs: list[str] = []
        self.tmp = tmp

    def ffmpeg(self, args, *, cwd=None, timeout=0, env=None):
        args = list(args)
        if "-filter_complex" in args:
            graph = args[args.index("-filter_complex") + 1]
            if "ass=" in graph:
                self.graphs.append(graph)
        out = Path(args[-1])
        if out.suffix in (".mp4", ".jpg", ".wav"):
            (cwd / out if cwd and not out.is_absolute() else out).write_bytes(b"x")
        return "fontselect: (Noto Sans CJK JP) -> /x/NotoSansCJK.ttc, 0, Noto Sans CJK JP Bold"


@pytest.fixture
def job(tmp_path, monkeypatch):
    tmp_path = JobDir(tmp_path)
    rec = Recorder(tmp_path)
    media = ff.Media(3.0, Fraction(30), False, 1080, 1920)
    monkeypatch.setattr(ff, "ffmpeg", rec.ffmpeg)
    monkeypatch.setattr(ff, "probe", lambda path: media)
    monkeypatch.setattr(
        ff,
        "measure",
        lambda path: {
            "input_i": -20.0,
            "input_tp": -3.0,
            "input_lra": 5.0,
            "input_thresh": -30.0,
            "target_offset": 0.0,
        },  # fmt: skip
    )
    monkeypatch.setattr(ff, "detect_cuts", lambda *a, **k: [])

    @contextlib.contextmanager
    def pick(cfg, warnings):
        yield enc.cpu()

    monkeypatch.setattr(enc, "pick", pick)
    for d in ("reframe", "subs", "narration"):
        (tmp_path / d).mkdir()
    (tmp_path / "reframe/clip.mp4").write_bytes(b"x")
    burned = [entry(0, "first line here", BOX, "一行目です"), entry(1, "second", LOW, "二行目です")]
    cues = {"lang": "ja", "source_lang": "en", "cues": [], "burned_in": burned, "matched_blocks": []}
    (tmp_path / "subs/cues.json").write_text(json.dumps(cues))
    (tmp_path / "ocr").mkdir()
    blocks = [{k: e[k] for k in ("id", "start", "end", "box", "frames")} for e in burned]
    (tmp_path / "ocr/ocr.json").write_text(json.dumps({"blocks": blocks}))  # every stored line is softened
    tmp_path.rec = rec
    return tmp_path


def render(job, mode=None, **request):
    captions = {"burned_in_mode": mode} if mode else {}
    (job / "job.json").write_text(json.dumps({"request": {"captions": captions, **request}}))
    return run_render(job)


def test_plain_and_blur_draw_the_same_text_and_only_blur_softens_the_source(job):
    plain = render(job, "plain")
    blur = render(job, "blur")
    graph_plain, graph_blur = job.rec.graphs
    assert "boxblur" not in graph_plain and graph_blur.count("boxblur") == 2
    p, b = plain["overlay"], blur["overlay"]
    assert (p["mode"], p["mode_source"]) == ("plain", "job") and (b["mode"], b["mode_source"]) == ("blur", "job")
    assert [d["id"] for d in p["draws"]] == [d["id"] for d in b["draws"]] == ["ocr0", "ocr1"]
    keys = ("text", "anchor", "font_px", "stroke_px", "first_frame", "stop_frame", "ass_cs", "text_bounds")
    assert [{k: d[k] for k in keys} for d in p["draws"]] == [{k: d[k] for k in keys} for d in b["draws"]]
    assert all(d["blur"] is None for d in p["draws"] + b["draws"])  # the blur plan softens, not the draws
    assert b["blur_plan"]["blurred_lines"] == b["blur_plan"]["stored_lines"] == 2 and p["blur_plan"] is None
    assert all(r["gate"] == "gte(n,0)*lt(n,60)" for r in b["blur_plan"]["regions"])
    assert p["fps"] == [30, 1] and p["canvas"] == [1080, 1920] and p["suppressed_effects"] == []
    assert [d["anchor"] for d in p["draws"]] == [[540, 1238], [540, 1325]]  # centres of the two boxes
    assert plain["shown"] == blur["shown"] and [s["draws"] for s in plain["shown"]] == [["ocr0@0"], ["ocr1@0"]]


def test_the_class_decides_when_the_job_does_not_and_a_job_can_override_it(job):
    from lss.classes.model import EFFECTIVE, SNAPSHOT

    (job / "classify").mkdir()
    (job / SNAPSHOT).write_text(json.dumps({EFFECTIVE: {"subtitles": {"burned_in_mode": "blur"}}}))
    got = render(job)["overlay"]
    assert (got["mode"], got["mode_source"]) == ("blur", "class") and "boxblur" in job.rec.graphs[-1]
    assert render(job, "plain")["overlay"]["mode"] == "plain"  # explicit plain beats class blur
    assert "boxblur" not in job.rec.graphs[-1]


def test_captions_off_means_no_overlay_but_blur_mode_still_softens_every_line(job):
    cues = json.loads((job / "subs/cues.json").read_text())
    (job / "job.json").write_text(json.dumps({"request": {"captions": {"enabled": False, "burned_in_mode": "blur"}}}))
    assert cues["burned_in"]
    got = run_render(job)["overlay"]
    assert got["draws"] == [] and got["enabled"] is False and job.rec.graphs[-1].count("boxblur") == 2


def test_a_line_that_is_only_kept_is_listed_with_its_reason_and_still_blurred(job):
    cues = json.loads((job / "subs/cues.json").read_text())
    cues["burned_in"][1].update(action="keep", reason="false_read", text=None)
    (job / "subs/cues.json").write_text(json.dumps(cues))
    got = render(job, "blur")["overlay"]
    assert [d["id"] for d in got["draws"]] == ["ocr0"] and got["skipped_counts"] == {"false_read": 1}
    assert job.rec.graphs[-1].count("boxblur") == 2  # every stored line, drawn over or not


def test_a_bad_mode_in_a_hand_written_job_is_bad_input(job):
    with pytest.raises(RenderError) as e:
        render(job, "sharp")
    assert e.value.code == "bad_input"


def test_render_json_names_the_colour_families(job):
    got = render(job)["colours"]
    assert got["translation"]["fill"] == "#FFFFFF" and got["translation"]["stroke"] == "#000000"
    assert got["commentary"]["back"] == "#FFDC4A" and got["commentary"]["contrast"]["ink"] > 11
