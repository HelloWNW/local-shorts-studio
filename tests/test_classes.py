from pathlib import Path

import pytest
from pydantic import ValidationError

from lss.classes import SFX_TAGS, ClassError, ClassStore, Edit, SubtitleLook, VideoClass, job_edit, style_note
from lss.classes.model import SNAPSHOT
from lss.config import TtsSettings, TtsVoice
from lss.orchestrator.runner import write_json
from lss.render.audio import DUCK_GAIN, duck_gain
from lss.render.ffmpeg import mix_graph
from lss.subs.ass import build_ass

FIT = {"description": "Videos about dogs.", "include": ["dogs"], "exclude": ["cats"]}
DOGS = {"id": "dogs", "name": "Dogs", "fit": FIT}


@pytest.fixture
def classes(tmp_path):
    return ClassStore(tmp_path / "classes", clock=lambda: 100.0)


def effective(classes, class_id):
    return classes.snapshot(classes.get(class_id))["effective"]


def test_cats_is_built_in_and_holds_the_defaults(classes):
    cats = classes.get("cats")
    assert (cats.status, cats.version, cats.created_by) == ("active", 1, "builtin")
    edit = effective(classes, "cats")
    usual = TtsSettings().voices
    assert edit["voice"] == {k: usual[k].model_dump(exclude_none=True) for k in ("ja", "en")}
    every = {c: "all" for c in ("surprise", "funny", "focus", "pop", "transition")}
    assert edit["sound"] == {"sfx": every, "sfx_max": 4, "sfx_volume": 1.0, "duck_db": -12}
    assert edit["music"] == {"bgm": {}, "volume": 0.25, "duck_db": -10, "fade_sec": 1.0}
    assert edit["frame"] == {"background": "#000000", "corner_radius_pct": 0}
    assert len(SFX_TAGS) == 6
    assert edit["prompts"] == {}
    assert not classes.dir.exists()  # reading creates nothing


def test_the_voice_of_cats_is_the_one_in_the_config(tmp_path):
    voice = TtsVoice(voice_caption="someone else", speed=1.1)
    store = ClassStore(tmp_path, voices={**TtsSettings().voices, "en": voice, "fr": voice})
    assert effective(store, "cats")["voice"]["en"]["voice_caption"] == "someone else"


def test_new_class_is_a_draft_and_takes_missing_fields_from_cats(classes):
    voice = {"voice_caption": "a calm old man", "speed": 1.0}
    new = classes.create(
        {**DOGS, "edit": {"voice": {"en": voice}, "sound": {"sfx_max": 2}, "prompts": {"persona": ""}}}
    )
    assert (new.status, new.version, new.created_by, new.created_at) == ("draft", 1, "mcp", 100.0)
    again = ClassStore(classes.dir)  # it is on disk
    assert list(again.all()) == ["cats", "dogs"] and again.get("dogs") == new
    edit = effective(again, "dogs")
    assert edit["sound"]["sfx_max"] == 2 and edit["sound"]["duck_db"] == -12
    # A voice is one field: nothing of the cats voice (its reference clip) gets mixed in.
    assert edit["voice"]["en"]["voice_caption"] == "a calm old man" and "reference" not in edit["voice"]["en"]
    assert edit["voice"]["ja"]["reference"] == "cute"


def test_a_change_to_cats_reaches_the_classes_that_leave_the_field_out(classes):
    classes.create({**DOGS, "edit": {"prompts": {"script": ""}}})
    classes.patch("cats", {"edit": {"prompts": {"persona": "cheeky", "script": "short"}}})
    assert classes.get("cats").version == 2
    assert effective(classes, "dogs")["prompts"] == {"persona": "cheeky", "script": ""}  # "" = none, on purpose


def test_patch_merges_removes_and_counts_versions(classes):
    classes.create({**DOGS, "edit": {"subtitles": {"primary": "#FF0000", "accent": "#00FF00"}}})
    out = classes.patch(
        "dogs", {"status": "active", "edit": {"subtitles": {"accent": None}}, "fit": {"include": ["puppies"]}}
    )
    assert (out.version, out.status, out.edit.subtitles.primary, out.edit.subtitles.accent) == (
        2,
        "active",
        "#FF0000",
        None,
    )
    assert out.fit.include == ["puppies"] and out.fit.description == FIT["description"]
    for bad in ({"id": "x2"}, {"version": 9}, {"name": None}, {"status": "gone"}, {"edit": {"surprise": 1}}, []):
        with pytest.raises(ValidationError):
            classes.patch("dogs", bad)
    assert classes.get("dogs").version == 2


@pytest.mark.parametrize(
    "change",
    [
        {"id": "../evil"},
        {"id": "Dogs"},
        {"id": "d"},
        {"id": "dogs\n"},
        {"created_by": "builtin"},
        {"fit": {"description": ""}},
        {"fit": {**FIT, "include": ["x" * 121]}},
        {"edit": {"prompts": {"persona": "x" * 2001}}},
        {"edit": {"subtitles": {"primary": "red"}}},
        {"edit": {"subtitles": {"font": "Comic Sans"}}},
        {"edit": {"sound": {"sfx_tags": ["explosion"]}}},
        {"edit": {"voice": {"en": {"voice_caption": "x", "reference": "../../secret"}}}},
    ],
)
def test_bad_classes_are_refused(classes, change):
    with pytest.raises(ValidationError):
        classes.create({**DOGS, **change})
    assert not classes.dir.exists()


def test_create_never_overwrites(classes, capsys):
    classes.create(DOGS)
    for taken in ("dogs", "cats"):
        with pytest.raises(ClassError, match="exists"):
            classes.create({**DOGS, "id": taken})
    (classes.dir / "birds.json").write_text("{broken")
    with pytest.raises(ClassError, match="exists"):
        classes.create({**DOGS, "id": "birds"})
    assert list(classes.all()) == ["cats", "dogs"]  # a broken file does not take the others down
    assert capsys.readouterr().err.count("birds.json ignored") == 1


def test_disabled_classes_are_not_candidates(classes):
    classes.create(DOGS)
    classes.patch("cats", {"status": "disabled"})
    assert [c.id for c in classes.candidates()] == ["dogs"]


def test_job_edit(tmp_path, classes):
    assert job_edit(tmp_path) == Edit()
    write_json(tmp_path / SNAPSHOT, classes.snapshot(classes.get("cats")))
    assert job_edit(tmp_path).sound.sfx_max == 4
    write_json(tmp_path / SNAPSHOT, {"id": "cats"})
    with pytest.raises(ValueError):
        job_edit(tmp_path)


def test_style_note():
    assert style_note(None, "") == ""
    assert style_note("be dry", None).endswith("\nbe dry")


# ---------- what the edit does to the picture and the sound ----------


def ass(look=None, style="standard", lang="ja", **options):
    cues = [{"start": 0, "end": 1, "text": "やあ"}]
    captions = [{"start": 1, "end": 2, "text": "the viewers", "kind": k} for k in ("narration", "reaction", "emphasis")]
    return build_ass(cues, lang, 3, style=style, captions=captions, title=["a", "b"], look=look, **options)


def styles(text):
    return {r.split(",")[0]: r.split(",") for r in text.splitlines() if r.startswith("Style: ")}


@pytest.mark.parametrize("style", ["standard", "emphasis"])
@pytest.mark.parametrize("lang", ["ja", "en"])
def test_cats_look_is_byte_identical_to_the_style_files(classes, style, lang):
    look = SubtitleLook.model_validate(effective(classes, "cats")["subtitles"])
    assert ass(look, style, lang) == ass(None, style, lang)


def test_class_colours_font_and_size():
    plain = styles(ass())
    text = ass(
        SubtitleLook(font="Noto Serif CJK JP", primary="#102030", outline="#405060", accent="#708090", size_scale=1.2)
    )
    new = styles(text)
    assert {r[1] for r in new.values()} == {"Noto Serif CJK JP"}
    assert new["Style: Dialogue"][3] == "&H00302010"  # speech follows the class
    assert new["Style: Dialogue"][5:7] == ["&H28605040"] * 2  # the box keeps its transparency
    # Commentary and titles are their own family: dark ink on a solid light box, whatever the class says.
    for name in ("Narration", "InnerVoice", "Emphasis", "Reaction", "Title1", "Title2"):
        row = new[f"Style: {name}"]
        assert row[3:5] == ["&H005C1030"] * 2 and row[5:7] == ["&H004ADCFF"] * 2 and row[15] == "3" and row[17] == "0"
    assert int(new["Style: Dialogue"][2]) == 98 and new["Style: Title1"][2] == plain["Style: Title1"][2]
    assert "{\\c&H441286&}viewers{\\c}" in text  # the key word is commentary's berry, not the class accent
    assert "Noto Serif," in ass(SubtitleLook(font="Noto Serif CJK JP"), lang="en")


def test_sound_of_cats_is_what_it_was():
    assert duck_gain(-12) == duck_gain(None) == DUCK_GAIN
    assert duck_gain(0) == 1.0 and duck_gain(-6) == 0.5
    effect = type("E", (), {"time": 1.0})()
    assert "volume=0.5,adelay" in mix_graph(3, has_audio=True, effects=[effect])
    assert "volume=0.75,adelay" in mix_graph(3, has_audio=True, effects=[effect], sfx_volume=1.5)


@pytest.mark.parametrize(("name", "layout"), [("observation", "full_bleed"), ("commentary", "bands")])
def test_the_example_classes_in_the_docs_are_valid_drafts(name, layout):
    path = Path(__file__).parent.parent / "docs" / "examples" / "classes" / f"{name}.json"
    found = VideoClass.model_validate_json(path.read_text(encoding="utf-8"))
    assert (found.id, found.status, found.edit.frame.layout) == (name, "draft", layout)
    assert found.edit.prompts.focus and found.edit.prompts.script
