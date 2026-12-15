import pytest

from lss.subs.native import foreign_bits, hard_bits, katakana_suspects


@pytest.mark.parametrize(
    ("source", "text", "found"),
    [
        ("double pet!", "ダブルペット！", ["ダブルペット"]),  # issue #50
        ("Double pet, double pet!", "ダブルペットだ", ["ダブルペット"]),  # a capital that only starts a sentence
        ("that is so cute", "キュートすぎる", ["キュート"]),
        ("give him a double pet", "ダブルなでなでしてあげて", ["ダブル"]),  # only a hint: the check pass keeps it
        ("I love this cake", "このケーキ大好き", []),  # too short to tell: the check pass decides
        ("my phone is dead", "スマホが死んだ", []),
        ("we went to Disneyland", "ディズニーランドに行った", []),  # names and brands stay
    ],
)
def test_katakana_suspects(source, text, found):
    assert katakana_suspects(source, text, "ja") == found


def test_katakana_suspects_only_for_japanese():
    assert katakana_suspects("double pet", "ダブルペット", "en") == []
    assert katakana_suspects("二つ", "ダブルペット", "ja") == []


def test_foreign_bits_finds_chinese_characters_and_words():
    assert foreign_bits(["只剩一个了"], "ja") == ["剩", "个", "只剩"]
    assert foreign_bits(["我们一起去吧"], "ja") == ["们", "吧", "我们", "一起"]
    assert foreign_bits(["あと一つだけ", "只今戻りました"], "ja") == []  # 只 alone is Japanese
    assert foreign_bits(["只剩"], "en") == []


def test_hard_bits_for_young_viewers():
    assert hard_bits(["想定外展開で驚愕"], "ja") == ["愕", "想定外展開"]  # 愕: a rare (JIS level 2) kanji
    assert hard_bits(["まさかの展開"], "ja") == []
    assert hard_bits(["剩"], "ja") == []  # Chinese is foreign_bits' business
    assert hard_bits(["whatever"], "en") == []
