"""Sentence and cue segmentation from word timestamps (docs/decisions/subtitle-approach.md)."""

from itertools import pairwise

from lss.asr.segment import build_cues, build_sentences, wrap_lines


def w(start, end, word, p=0.9):
    return {"start": start, "end": end, "word": word, "probability": p}


def latin_words(text, start=0.0, step=0.3, gap=0.0):
    out, t = [], start
    for tok in text.split():
        out.append(w(t, t + step - 0.05, " " + tok))
        t += step + gap
    return out


def test_sentences_split_on_final_punctuation():
    words = latin_words("Hello there. How are you? Fine!")
    s = build_sentences(words, "en")
    assert [x["text"] for x in s] == ["Hello there.", "How are you?", "Fine!"]
    assert s[0]["words"] == [0, 2] and s[1]["words"] == [2, 5] and s[2]["words"] == [5, 6]
    assert s[1]["start"] == words[2]["start"] and s[1]["end"] == words[4]["end"]
    assert all(x["language"] == "en" for x in s)
    assert [x["id"] for x in s] == [0, 1, 2]


def test_sentences_split_on_long_pause_and_max_duration():
    words = latin_words("no punctuation here") + latin_words("after the pause", start=5.0)
    assert [x["text"] for x in build_sentences(words, "en")] == ["no punctuation here", "after the pause"]
    long = latin_words(" ".join(["word"] * 200))  # 60 s, no punctuation, no pauses
    s = build_sentences(long, "en", max_sentence_sec=30.0)
    assert len(s) >= 2 and all(x["end"] - x["start"] <= 30.0 for x in s)


def test_sentences_cjk_tokens_join_without_spaces():
    toks = ["今日", "は", "晴れ", "です", "。", "明日", "も", "。"]
    words = [w(i * 0.2, i * 0.2 + 0.15, t) for i, t in enumerate(toks)]
    s = build_sentences(words, "ja")
    assert [x["text"] for x in s] == ["今日は晴れです。", "明日も。"]


def test_sentences_other_scripts_final_marks():
    words = [w(0, 0.3, " यह"), w(0.3, 0.6, " ठीक"), w(0.6, 0.9, " है।"), w(0.9, 1.2, " हाँ")]
    assert len(build_sentences(words, "hi")) == 2
    words = [w(0, 0.3, " کیا"), w(0.3, 0.6, " ہے؟"), w(0.6, 0.9, " ہاں۔")]
    assert len(build_sentences(words, "ur")) == 2


def test_sentences_per_word_language_override():
    words = latin_words("Hello there.") + [w(1.0, 1.2, "こんにちは"), w(1.2, 1.3, "。")]
    s = build_sentences(words, "en", word_languages=["en", "en", "ja", "ja"])
    assert [x["language"] for x in s] == ["en", "ja"]
    assert s[1]["text"] == "こんにちは。"


def test_sentences_empty():
    assert build_sentences([], "en") == []


def test_cues_respect_limits_and_prefer_clause_breaks():
    text = "This is a fairly long sentence, which keeps going for quite a while, and then it finally ends."
    words = latin_words(text, step=0.4)
    sents = build_sentences(words, "en")
    cues = build_cues(sents, words)
    assert len(cues) >= 2
    for c in cues:
        assert c["end"] - c["start"] <= 7.0 + 1e-6
        lines = c["text"].split("\n")
        assert len(lines) <= 2 and all(len(x) <= 42 for x in lines)
        assert c["sentences"] == [0]
    assert cues[0]["text"].replace("\n", " ").endswith(",")  # cut after the clause comma
    joined = " ".join(c["text"].replace("\n", " ") for c in cues)
    assert joined == text


def test_cues_cjk_line_length():
    toks = list("これはとても長い日本語の文章で、字幕の一行に収まらないので分割する必要があります。")
    words = [w(i * 0.15, i * 0.15 + 0.1, t) for i, t in enumerate(toks)]
    cues = build_cues(build_sentences(words, "ja"), words)
    for c in cues:
        assert all(len(x) <= 20 for x in c["text"].split("\n"))
    assert "".join(c["text"].replace("\n", "") for c in cues) == "".join(toks)


def test_cues_merge_short_and_never_overlap():
    words = [w(0.0, 0.2, " Hi."), w(0.25, 0.5, " Yes,"), w(0.55, 2.0, " sure."), w(2.05, 2.3, " Ok.")]
    sents = build_sentences(words, "en")
    cues = build_cues(sents, words)
    for a, b in pairwise(cues):
        assert a["end"] <= b["start"]
    assert all(c["end"] - c["start"] >= 0.8 - 1e-6 or len(cues) == 1 for c in cues[:-1])
    # small gaps (< 0.2 s) are closed by extending the earlier cue
    for a, b in pairwise(cues):
        assert b["start"] - a["end"] == 0 or b["start"] - a["end"] >= 0.2


def test_wrap_lines():
    assert wrap_lines("short text", 42) == "short text"
    two = wrap_lines("a b c d e f g h i j k l m n o p q r s t u v w x y z aa bb cc dd", 42)
    assert two.count("\n") == 1 and all(len(x) <= 42 for x in two.split("\n"))
    assert wrap_lines("今日は晴れです明日は雨になるでしょうと天気予報は言いました", 20, cjk=True).count("\n") == 1
