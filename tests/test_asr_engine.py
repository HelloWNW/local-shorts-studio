"""Engine: mixed-language runs, Hindi/Urdu guard, platform tracks, sentences and cues (fake model)."""

import pytest

from lss.asr.engine import track_transcript, transcribe_audio

SR = 16000
CODE = {1.0: "en", 2.0: "ja", 3.0: "hi"}
TEXT = {"en": [" Hello", " there."], "ja": ["こんにちは", "。"], "hi": [" नमस्ते", "।"]}


class W:
    def __init__(self, start, end, word, probability=0.9):
        self.start, self.end, self.word, self.probability = start, end, word, probability


class S:
    def __init__(self, words):
        self.words = words
        self.start, self.end = words[0].start, words[-1].end
        self.text = "".join(w.word for w in words)


class LangModel:
    """Fake model: the sample value tells the language (1.0 en, 2.0 ja, 3.0 hi)."""

    def __init__(self, twin_probs=None):
        self.twin_probs = twin_probs
        self.detect_calls, self.transcribe_calls = [], []

    def detect_language(self, audio):
        lang = CODE[max(set(audio), key=audio.count)]  # majority of samples, like a real mixed window
        self.detect_calls.append(lang)
        if lang == "hi" and self.twin_probs:
            probs = sorted(self.twin_probs.items(), key=lambda kv: -kv[1])
            return probs[0][0], probs[0][1], probs
        return lang, 0.95, [(lang, 0.95), ("de", 0.05)]

    def transcribe(self, audio, language=None, **kw):
        self.transcribe_calls.append({"language": language, "n": len(audio), **kw})
        toks = TEXT.get(language, TEXT["en"])
        return iter([S([W(1.0, 1.5, toks[0]), W(1.5, 1.8, toks[1])])]), None


def audio(*parts):
    """parts: (seconds, value) pieces."""
    return [v for sec, v in parts for _ in range(int(sec * SR))]


def test_mixed_language_is_split_into_runs():
    model = LangModel()
    out = transcribe_audio(audio((30, 1.0), (30, 2.0)), load_model=lambda: model, vad=lambda a: [(0, 28), (31, 59)])
    # 10 s language-ID chunks over speech: 0-10, 10-20, 20-28 | 31-41, 41-51, 51-59; then short windows near the switch
    assert model.detect_calls[:6] == ["en"] * 3 + ["ja"] * 3
    assert [c["language"] for c in model.transcribe_calls] == ["en", "ja"]
    assert [(r["language"], r["start"], r["end"]) for r in out["language_runs"]] == [("en", 0, 28), ("ja", 31, 59)]
    assert any(w.startswith("mixed_language: en 0.0-28.0 s, ja 31.0-59.0 s") for w in out["warnings"])
    # ja words are offset by the run start
    assert [w["start"] for w in out["words"]] == [1.0, 1.5, 32.0, 32.5]
    assert [s["language"] for s in out["sentences"]] == ["en", "ja"]
    assert [s["text"] for s in out["sentences"]] == ["Hello there.", "こんにちは。"]
    assert out["cues"] and out["source"] == "asr"


def test_single_language_transcribes_whole_audio_once():
    model = LangModel()
    out = transcribe_audio(audio((20, 1.0)), load_model=lambda: model, vad=lambda a: [(0, 20)])
    assert len(model.transcribe_calls) == 1 and model.transcribe_calls[0]["n"] == 20 * SR
    assert out["language"] == "en" and len(out["language_runs"]) == 1
    assert out["language_windows"] == [
        {"start": 0, "end": 10.0, "language": "en", "p": 0.95},
        {"start": 10.0, "end": 20, "language": "en", "p": 0.95},
    ]
    assert out["sentences"][0]["words"] == [0, 2]
    assert out["cues"][0]["text"] == "Hello there."


def test_hindi_urdu_guard_uses_title_script():
    model = LangModel(twin_probs={"hi": 0.52, "ur": 0.45})
    out = transcribe_audio(
        audio((20, 3.0)), load_model=lambda: model, vad=lambda a: [(0, 20)], hints={"script": "Arab"}
    )
    assert out["language"] == "ur"
    assert model.transcribe_calls[0]["language"] == "ur"
    assert any(w.startswith("script_ambiguous: hi/ur") for w in out["warnings"])


def test_hindi_clear_win_not_touched():
    model = LangModel(twin_probs={"hi": 0.9, "ur": 0.05})
    out = transcribe_audio(
        audio((20, 3.0)), load_model=lambda: model, vad=lambda a: [(0, 20)], hints={"script": "Arab"}, twin_default="ur"
    )
    assert out["language"] == "hi" and not any("script_ambiguous" in w for w in out["warnings"])


GOOD_TRACK = {
    "file": "subtitles/en.manual.vtt",
    "lang": "en",
    "cues": [
        {"start": 0.5, "end": 9.5, "text": "Hello and welcome."},
        {"start": 10.0, "end": 19.5, "text": "Bye now."},
    ],
}


def test_manual_platform_track_replaces_transcription():
    model = LangModel()
    out = transcribe_audio(
        audio((20, 1.0)), load_model=lambda: model, vad=lambda a: [(0, 20)], platform_tracks=[GOOD_TRACK]
    )
    assert model.transcribe_calls == []
    assert out["source"] == "platform_manual" and out["platform_track"] == "subtitles/en.manual.vtt"
    assert out["words"] is None
    assert [s["text"] for s in out["sentences"]] == ["Hello and welcome.", "Bye now."]
    assert out["sentences"][0]["cues"] == [0, 1] and out["cues"][1]["sentences"] == [1]


def test_bad_platform_track_falls_back_to_asr_with_reason():
    model = LangModel()
    shifted = dict(GOOD_TRACK, cues=[dict(c, start=c["start"] + 6, end=c["end"] + 6) for c in GOOD_TRACK["cues"]])
    out = transcribe_audio(
        audio((20, 1.0)), load_model=lambda: model, vad=lambda a: [(0, 20)], platform_tracks=[shifted]
    )
    assert out["source"] == "asr" and len(model.transcribe_calls) == 1
    assert any(w.startswith("platform track subtitles/en.manual.vtt not used: timing") for w in out["warnings"])


def test_platform_track_in_other_language_is_ignored():
    model = LangModel()
    ja = dict(GOOD_TRACK, lang="ja", file="subtitles/ja.manual.vtt")
    out = transcribe_audio(audio((20, 1.0)), load_model=lambda: model, vad=lambda a: [(0, 20)], platform_tracks=[ja])
    assert out["source"] == "asr" and not any("platform track" in w for w in out["warnings"])


def test_forced_language_still_uses_platform_track():
    model = LangModel()
    out = transcribe_audio(
        audio((20, 1.0)), load_model=lambda: model, vad=lambda a: [(0, 20)], language="en", platform_tracks=[GOOD_TRACK]
    )
    assert model.detect_calls == [] and out["source"] == "platform_manual"


def test_track_transcript_cjk_joins_without_spaces():
    sents, cues = track_transcript(
        [{"start": 0, "end": 1, "text": "今日は"}, {"start": 1, "end": 2, "text": "晴れ。"}], "ja"
    )
    assert [s["text"] for s in sents] == ["今日は晴れ。"]
    assert cues[0]["sentences"] == [0] == cues[1]["sentences"]


@pytest.mark.parametrize("value", [1.0])
def test_speechless_has_empty_new_fields(value):
    out = transcribe_audio(audio((20, value)), load_model=lambda: None, vad=lambda a: [])
    assert out["speechless"] is True
    assert out["words"] == [] and out["sentences"] == [] and out["cues"] == [] and out["language_runs"] == []


def test_mixed_language_without_vad_pause_is_split_at_the_switch():
    # one VAD interval over both languages (TTS barely pauses); the fine VAD sees a short pause at 15.0-15.3 s
    model = LangModel()
    out = transcribe_audio(
        audio((15, 1.0), (21, 2.0)),
        load_model=lambda: model,
        vad=lambda a: [(0, 36)],
        pauses=lambda a: [(0, 15.0), (15.3, 36)],
    )
    runs = [(r["language"], r["start"], r["end"]) for r in out["language_runs"]]
    assert [r[0] for r in runs] == ["en", "ja"]
    assert runs[0][2] == pytest.approx(15.15) and runs[1][1] == pytest.approx(15.15)
    assert [c["language"] for c in model.transcribe_calls] == ["en", "ja"]
    assert model.transcribe_calls[0]["n"] == int(15.15 * SR)


class OneReply(LangModel):
    def __init__(self, *words):
        super().__init__()
        self.words = [W(*w) for w in words]

    def transcribe(self, audio, **kw):
        return iter([S(self.words)]), None


SPOKEN = [(0.0, 0.4, " For", 0.7), (0.4, 0.8, " ages.", 0.99)]


def run(*words):
    return transcribe_audio(audio((20, 1.0)), load_model=lambda: OneReply(*words), vad=lambda a: [(0, 20)])


def test_text_written_for_noise_is_dropped():
    """Real case: cat sounds after the last sentence, once as a made-up question, once as dots."""
    noise = [(0.8, 1.3, " How", 0.001), (1.3, 1.5, " are", 0.1), (1.5, 2.9, " you", 0.89), (2.9, 7.2, " guys?", 0.03)]
    dots = [(0.8, 1.9, " ...", 0.01), (2.4, 3.1, " ...", 0.6), (3.1, 4.7, " ...", 0.96)]
    for extra in (noise, dots):
        out = run(*SPOKEN, *extra)
        assert [s["text"] for s in out["sentences"]] == ["For ages."] == [c["text"] for c in out["cues"]]
        assert len(out["words"]) == 2 and not out["speechless"]
        assert any("dropped" in w for w in out["warnings"])
    out = run(*SPOKEN, (0.8, 1.2, " Really", 0.2), (1.2, 1.5, " quiet.", 0.5))  # unsure, but speech
    assert len(out["sentences"]) == 2


def test_nothing_but_noise_is_speechless():
    out = run((0.0, 4.0, " ...", 0.9))
    assert out["speechless"] and out["language"] is None and out["sentences"] == out["cues"] == out["words"] == []


def test_a_word_stretched_over_silence_ends_early():
    out = run(SPOKEN[0], (0.4, 6.0, " ages.", 0.99))
    assert out["cues"][0]["end"] == 1.9
