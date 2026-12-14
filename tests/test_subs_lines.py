"""Line rules: limits, kinsoku and break positions per language."""

import pytest

from lss.subs.lines import NO_LINE_END, NO_LINE_START, RULES, clean_text, is_spoken, rules_for, split_text

JA = [
    "ねえ君たち、もう一人座れる場所ある？そこでいいよ。ところで、どこから来たの？",
    "ダブルなでなでを見てよ、これはしばらく語り草になるだろうね",
    "「え、これって本当に猫なの？」とMicrosoft Teamsで聞かれたけど、ちょっと答えに困ってしまった。",
    "スーパーカリフラジリスティックエクスピアリドーシャス",
    "あ" * 70,
]
EN = [
    "hey guys do you have room for one more just right there so where are you guys from",
    "Let's look at the double pet. Oh, they'll be talking about this for ages!",
    "x" * 70,
]


@pytest.mark.parametrize(("lang", "text"), [("ja", t) for t in JA] + [("en", t) for t in EN])
def test_limits_hold_and_no_text_is_lost(lang, text):
    rules = RULES[lang]
    cues = split_text(text, rules)
    for cue in cues:
        lines = cue.split("\n")
        assert len(lines) <= rules.max_lines
        assert all(0 < len(x) <= rules.max_chars for x in lines)
    assert "".join("".join(cues).split()) == "".join(text.split())


@pytest.mark.parametrize("text", JA[:4])
def test_ja_kinsoku(text):
    for line in (x for cue in split_text(text, RULES["ja"]) for x in cue.split("\n")):
        assert line[0] not in NO_LINE_START
        assert line[-1] not in NO_LINE_END


def test_ja_breaks_after_punctuation_and_particles():
    assert split_text("今日はトルコのイスタンブールで新しい友達を作ろうと思います", RULES["ja"]) == [
        "今日はトルコのイスタンブールで\n新しい友達を作ろうと思います"
    ]
    assert split_text("ねえ君たち、もう一人座れる場所ある？", RULES["ja"]) == ["ねえ君たち、\nもう一人座れる場所ある？"]


def test_ja_no_short_clause_dangles_at_a_line_end():
    cues = split_text("ねえみんな、もう一人座れる？ここちょうどいいね で、どこ出身？", RULES["ja"])
    lines = [x for c in cues for x in c.split("\n")]
    assert "".join(lines).replace(" ", "") == "ねえみんな、もう一人座れる？ここちょうどいいねで、どこ出身？"
    assert not any(x.endswith("で、") for x in lines)


def test_ja_compound_words_stay_whole():
    for word, cut in (("落ち着き", 2), ("使い方", 2), ("当たり前", 3)):
        text = f"この{word}だ"
        assert RULES["ja"].penalty(text, 2 + cut) > 20, word
    assert RULES["ja"].penalty("家に帰る", 2) < 5  # に is a particle


def test_symbols_without_a_glyph_are_removed():
    assert clean_text("好き❤️✨☠ ★♪♥→ 5°C ™ ㊙ 1️⃣ 🇯🇵💀") == "好き♥ ★♪♥→ 5°C ™ ㊙ 1"


def test_ja_keeps_latin_words_whole():
    text = " ".join(split_text("昨日の夜にMicrosoftの人たちと会った話をします", RULES["ja"])).replace("\n", " ")
    assert "Microsoft" in text


def test_en_breaks_only_at_spaces_and_not_after_articles():
    cues = split_text("He finally opened the box and it was the biggest surprise of the whole year", RULES["en"])
    words = " ".join(cues).replace("\n", " ").split()
    assert words == "He finally opened the box and it was the biggest surprise of the whole year".split()
    for line in (x for c in cues for x in c.split("\n")):
        assert line.split()[-1] not in ("the", "of")


def test_cues_end_at_sentence_ends():
    text = "That is all there is to say about the cats. Now for something completely new and different!"
    assert [c[-1] for c in split_text(text, RULES["en"])] == [".", "!"]


def test_a_new_sentence_starts_on_its_own_line():
    assert split_text("そうだね。じゃあ行こうか", RULES["ja"]) == ["そうだね。\nじゃあ行こうか"]


def test_short_empty_and_dirty_text():
    assert split_text("はい", RULES["ja"]) == ["はい"]
    assert split_text(" \n ", RULES["en"]) == []
    assert clean_text("so  cute\n🐱​❤️ ") == "so cute ♥"


def test_unknown_language():
    with pytest.raises(ValueError, match="'xx'"):
        rules_for("xx")


def test_text_that_says_nothing_is_not_spoken():
    for text in (
        "",
        "...",
        "…",
        "？！",
        "♪",
        "♪ la la ♪",
        "[music]",
        "(purring)",
        "*meow*",
        "Uh,",
        "um... hmm",
        "えーと、",
    ):
        assert not is_spoken(text), text
    for text in ("No.", "うん", "はい。", "Uh, just right there.", "42", "नमस्ते", "(sighs) fine"):
        assert is_spoken(text), text
