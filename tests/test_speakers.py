"""Who is talking: voices from the sound, one label per voice (no model: fake embeddings and scripted answers).

The dialogue replays reel 19 (a street interview): the labels used to be guessed line by line."""

import shutil

import pytest

from brain_fixtures import fake_slots, make_job, sentence, transcript
from lss.asr import voices
from lss.asr.engine import transcribe_audio
from lss.brain.job import load_transcript
from lss.brain.propose import _schema, class_body
from lss.brain.scene import identify_voices, voice_lines
from lss.brain.script import voice_labels, write_script
from lss.qa.content import check_voices
from lss.subs.ass import SPEECH_BOTTOM, Layout, build_ass, centre_zone, centred_texts
from lss.subs.cues import Unit, build_cues
from lss.subs.lines import rules_for
from test_asr_engine import LangModel, S, W, audio
from test_brain_script import NOFACT, NOSHORT, PLAN, SCENE, _written, localized

RATE = 16000
# (start, end, voice, text): what reel 19 says, the second voice is the person answering.
REEL = [
    (0.0, 1.04, "A", "Does height matter in a man?"),
    (1.16, 2.28, "B", "Height, 100%."),
    (2.28, 3.9, "A", "Step on the scale."),
    (3.98, 5.34, "A", "Step on the scale, don't run."),
    (5.58, 6.38, "A", "Why are you running?"),
    (8.0, 8.88, "A", "Double standard."),
]
# A short line is a worse sample of its voice: closer to the other one, as measured on real clips.
SAMPLES = {0.0: [1, 0], 1.16: [0, 1], 2.28: [0.9, 0.2], 3.98: [0.95, 0.1], 5.58: [0.5, 0.45], 8.0: [0.6, 0.3]}


def words():
    out = []
    for start, end, _, text in REEL:
        parts = text.split()
        step = (end - start) / len(parts)
        for k, w in enumerate(parts):
            out.append({"start": start + k * step, "end": start + (k + 1) * step, "word": " " + w})
    return out


class Sound:
    """Audio whose slices know where they start, so the fake embedder can answer for them."""

    def __getitem__(self, part):
        return part.start / RATE


def embed(start):
    return SAMPLES[min(SAMPLES, key=lambda s: abs(s - start))]


def test_two_voices_and_short_lines_join_the_closest():
    said = words()
    ids = voices.by_embedding(Sound(), said, embed)
    by_line = [{ids[i] for i, w in enumerate(said) if s - 0.01 <= w["start"] < e - 0.01} for s, e, _, _ in REEL]
    assert by_line == [{"S1"}, {"S2"}, {"S1"}, {"S1"}, {"S1"}, {"S1"}]
    assert [v["id"] for v in voices.summary(said, ids)] == ["S1", "S2"]


def test_one_voice_takes_everything():
    said = words()
    assert set(voices.by_embedding(Sound(), said, lambda _: [1, 0])) == {"S1"}


def test_a_short_sound_never_starts_a_voice():
    said = [{"start": 0, "end": 2, "word": " one."}, {"start": 3, "end": 3.6, "word": " ha."},
            {"start": 5, "end": 7, "word": " two."}]  # fmt: skip
    # The laugh sounds like nobody (below the assign threshold): it stays without a voice.
    ids = voices.by_embedding(Sound(), said, lambda start: [0, 1] if 2.5 < start < 4 else [1, 0])
    assert ids == ["S1", "S1", "S1"]  # one voice found: there is nobody else it could be
    said.append({"start": 8, "end": 10, "word": " other."})
    heard = {0.0: [1, 0, 0], 3.0: [0, 0, 1], 5.0: [1, 0, 0], 8.0: [0, 1, 0]}
    assert voices.by_embedding(Sound(), said, lambda start: heard[round(start)]) == ["S1", None, "S1", "S2"]


def test_turns_give_each_word_the_speaker_who_covers_it():
    said = [{"start": 0.0, "end": 1.0}, {"start": 1.0, "end": 2.0}, {"start": 5.0, "end": 6.0}]
    turns = [(0.0, 1.2, "SPEAKER_01"), (1.2, 2.5, "SPEAKER_00")]
    assert voices.by_turns(said, turns) == ["S1", "S2", None]
    assert voices.by_turns(said, [(0.0, 1.0, "x")]) == ["S1"] * 3


def test_backend_choice(monkeypatch):
    monkeypatch.delenv(voices.BACKEND_ENV, raising=False)
    assert [n for n, _ in voices.backends()] == [voices.DEFAULT_BACKEND, *(
        ["speechbrain"] if voices.DEFAULT_BACKEND != "speechbrain" else [])]  # fmt: skip
    monkeypatch.setenv(voices.BACKEND_ENV, "pyannote")
    assert [n for n, _ in voices.backends()] == ["pyannote", "speechbrain"]
    assert voices.backends("none") == []
    with pytest.raises(ValueError, match="LSS_ASR_DIARIZER"):
        voices.backends("other")


def test_token_comes_from_env_or_file(monkeypatch, tmp_path):
    monkeypatch.delenv(voices.TOKEN_ENV, raising=False)
    monkeypatch.delenv(voices.TOKEN_FILE_ENV, raising=False)
    assert voices._token() is None
    (tmp_path / "t").write_text("not-a-real-token\n")
    monkeypatch.setenv(voices.TOKEN_FILE_ENV, str(tmp_path / "t"))
    assert voices._token() == "not-a-real-token"


class TwoPeople(LangModel):
    def transcribe(self, sound, **kw):
        said = [W(0.0, 0.5, " Is"), W(0.5, 1.0, " it"), W(1.0, 2.0, " tall"), W(2.0, 3.0, " very"),
                W(3.0, 4.0, " tall")]  # fmt: skip
        return [S(said)], None


def _transcribe(*diarizers):
    return transcribe_audio(audio((10, 1.0)), load_model=lambda: TwoPeople(), vad=lambda a: [(0.0, len(a) / RATE)],
                            diarizers=diarizers)  # fmt: skip


def test_the_transcript_never_mixes_two_voices():
    out = _transcribe(("fake", lambda: lambda sound, said: ["S1", "S1", "S1", "S2", "S2"]))
    assert [(s["text"], s["voice"]) for s in out["sentences"]] == [("Is it tall", "S1"), ("very tall", "S2")]
    assert [c["voice"] for c in out["cues"]] == ["S1", "S2"]
    assert out["voices"] == [{"id": "S1", "seconds": 2.0}, {"id": "S2", "seconds": 2.0}] and out["diarizer"] == "fake"
    assert out["segments"][0]["voice"] == "S1"


def test_a_failed_backend_falls_back_and_then_gives_up_quietly():
    def broken():
        raise RuntimeError("model not downloaded")

    out = _transcribe(("pyannote", broken), ("speechbrain", lambda: lambda sound, said: ["S1"] * len(said)))
    assert out["diarizer"] == "speechbrain" and "no speaker detection with pyannote" in out["warnings"][0]
    out = _transcribe(("speechbrain", broken))
    assert out["voices"] == [] and out["diarizer"] is None and "voice" not in out["sentences"][0]
    assert out["sentences"][0]["text"] == "Is it tall very tall"


def test_subtitle_cues_keep_the_voices_apart():
    units = [Unit(0.0, 0.3, "Yes.", "en", voice="S1"), Unit(0.35, 0.7, "No.", "en", voice="S2")]
    cues = build_cues(units, ["はい", "いいえ"], rules_for("ja"), 5.0)
    assert [(c["text"], c["voice"]) for c in cues] == [("はい", "S1"), ("いいえ", "S2")]


# ---------- labels ----------


def test_labels_need_a_seen_speaker_and_stay_apart():
    seen = {"S2": "a woman in a white top"}
    got = voice_labels(["S1", "S2"], {"S1": "男性", "S2": "女性"}, seen)
    assert [(v["id"], v["label"]) for v in got] == [("S1", "A"), ("S2", "女性")]
    assert got[0]["how"].startswith("neutral") and "white top" in got[1]["how"]
    twice = voice_labels(["S1", "S2"], {"S1": "女性", "S2": "女性"}, {"S1": "a woman", "S2": "a woman"})
    assert [v["label"] for v in twice] == ["A", "B"]
    assert voice_labels(["S1"], {"S1": "女性"}, {"S1": "a woman"})[0]["label"] is None


def test_reel_19_has_one_label_per_voice(tmp_path):
    seen = [{"id": "S1", "sure": False, "who": "woman"}, {"id": "S2", "sure": True, "who": "woman, white top"}]
    said = [sentence(s, e, t) | {"voice": "S1" if v == "A" else "S2"} for s, e, v, t in REEL]
    job = make_job(tmp_path, transcript(said, duration=9.0), scene__scene={**SCENE, "voices": seen})
    plan = {**PLAN, "content_type": "talking", "characters": ["女性", "男性"]}
    loc = localized(
        "男の人の身長って大事？",
        "身長、絶対！",
        "体重計に乗って",
        "逃げないで乗ってよ",
        "なんで逃げるの？",
        "ダブルスタンダードだね",
    )
    labels = {
        "lines": [{"id": i, "key": True} for i in range(1, 7)],
        "voices": [{"voice": "S1", "label": "男性"}, {"voice": "S2", "label": "女性"}],
    }
    out = _written([], captions=[])
    with fake_slots([plan, *loc, labels, out, NOFACT, NOSHORT]) as (slots, fake):
        r = write_script(job, slots, "ja", voiceover="none")
        prompts = fake.prompts()
    # The voice the camera never showed keeps a neutral label, whatever the model picked for it.
    assert [(v["id"], v["label"]) for v in r["voices"]] == [("S1", "A"), ("S2", "女性")]
    assert [(d["voice"], d["speaker"]) for d in r["dialogue"]][:2] == [("S1", "A"), ("S2", "女性")]
    assert {d["speaker"] for d in r["dialogue"] if d["voice"] == "S1"} <= {"A"}
    assert r["voices"][0]["seconds"] > r["voices"][1]["seconds"] and "A" in r["characters"]
    prompt = next(p for p in prompts if p.startswith("Read the on-screen dialogue"))
    assert "(voice S2) Height, 100%." in prompt and "- S1: not seen on screen" in prompt
    assert "- S2: woman, white top" in prompt


def test_qa_warns_about_two_voices_with_one_label():
    two = {"voices": [{"id": "S1", "label": "女性"}, {"id": "S2", "label": "女性"}]}
    (found,) = check_voices(two)
    assert found["severity"] == "warn" and "女性" in found["detail"]
    assert check_voices({"voices": [{"id": "S1", "label": None}]}) == [] and check_voices({}) == []


# ---------- what the camera saw ----------


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_the_vision_model_looks_at_each_voice_while_it_speaks(tmp_path):
    from test_brain_scene import _video

    said = [sentence(0, 1, "Is it?") | {"voice": "S1"}, sentence(2, 3, "Yes.") | {"voice": "S2"}]
    job = make_job(tmp_path, transcript(said, duration=4.0))
    video = job / "reframe/clip.mp4"
    _video(video, seconds=4)
    (job / "scene").mkdir()
    lines = voice_lines(load_transcript(job), 0.0, 4.0)
    replies = [{"visible": False, "who": "", "sure": True}, {"visible": True, "who": "a woman", "sure": True}]
    with fake_slots(vision=replies) as (slots, fake):
        found, calls = identify_voices(video, 0.0, lines, job / "scene", slots)
        content = fake.calls("/v1/chat/completions")[1]["messages"][-1]["content"]
    assert found == [{"id": "S1", "sure": False, "who": ""}, {"id": "S2", "sure": True, "who": "a woman"}]
    assert "'Yes.'" in content[0]["text"] and len(content) == 4 and len(calls) == 2


# ---------- no zoom, and where the speaker subtitle sits ----------


def test_proposed_classes_never_zoom():
    schema = _schema(["Noto Sans"], [], ["funny"], ["calm"])["properties"]["effects"]["properties"]
    assert "zoom" not in schema["cut"]["enum"] and "punch_in" not in schema
    reply = {
        "name": "Dogs",
        "fit": {"description": "dogs", "include": ["a"], "exclude": ["b"]},
        "voice": {"reference": "none", "speed": 1.2, "ja": {"voice_caption": "声"}, "en": {"voice_caption": "voice"}},
        "subtitles": {"font": "Noto Sans CJK JP", "primary": "#ffffff", "outline": "#000000", "accent": "#ff0000"},
        "frame": {"background": "#000000", "corner_radius_pct": 0},
        "sfx": ["funny"],
        "bgm": "none",
        "effects": {"cut": "zoom", "text": "pop", "keywords": "colour", "title": "static", "shake": "no"},
        "prompts": {"persona": "", "highlight": "", "script": "", "metadata": ""},
    }
    fx = class_body(reply, "dogs")["edit"]["effects"]
    assert fx["cut"] == "none" and fx["punch_in"] == {"on": False}


@pytest.mark.parametrize("layout", [Layout(), Layout(top=250, bottom=90)])
def test_speaker_subtitles_stand_at_three_quarters_and_grow_upwards(layout):
    cues = [
        {"start": 0, "end": 1, "text": "短い", "speaker": "A"},
        {"start": 2, "end": 3, "text": "二行になる長い台詞の一行目\n二行目もある", "speaker": "B"},
    ]
    ass = build_ass(cues, "ja", 4, layout=layout)
    bottoms = []
    for row in ass.splitlines():
        if ",Dialogue,," not in row:
            continue
        y = int(row.split("\\pos(540,")[1].split(")")[0])
        head = row.split("}", 1)[0]
        size = int(head.split("\\fs")[1]) if "\\fs" in head else 82
        height = (row.count("\\N") + 0.6) * size + 24
        bottoms.append(y + height / 2)
        assert y - height / 2 >= centre_zone(layout)[1] - 4  # sizes are rounded
    assert len(bottoms) == 2 and all(0.75 * 1920 <= b <= 0.78 * 1920 for b in bottoms)
    assert max(bottoms) <= SPEECH_BOTTOM + 4 and not centred_texts(ass, layout)
    # At least one subtitle line is clear below, down to the bottom of the video area.
    assert 1920 - layout.bottom - max(bottoms) >= 82
    # Burned-in text in its place: it may go lower, but never into that line.
    zones = [(0.0, 4.0, (1310.0, 1500.0))]  # room left under it
    moved = build_ass(cues, "ja", 4, layout=layout, zones=zones)
    for row in moved.splitlines():
        if ",Dialogue,," in row:
            assert int(row.split("\\pos(540,")[1].split(")")[0]) <= 1920 - layout.bottom - 82
