import pytest

from lss.fetch.comments import CommentOptions, build_tree, count, max_depth, to_tree, trim


def c(id, parent="root", likes=0, ts=0):
    return {"id": id, "parent": parent, "like_count": likes, "timestamp": ts, "author": f"u{id}", "text": f"t{id}"}


FLAT = [
    c("a", likes=5),
    c("b", likes=50),
    c("c", likes=1),
    c("a1", "a", likes=3),
    c("a2", "a", likes=9),
    c("a2x", "a2", likes=1),
    c("a2xy", "a2x", likes=0),
    c("b1", "b", likes=2),
]


def ids(nodes):
    return [n["id"] for n in nodes]


def test_build_tree_nests_and_keeps_fields():
    tree = build_tree(FLAT)
    assert ids(tree) == ["a", "b", "c"]
    assert ids(tree[0]["replies"]) == ["a1", "a2"]
    assert set(tree[0]) == {"id", "author", "text", "likes", "reply_count", "timestamp", "replies"}
    assert max_depth(tree) == 3
    assert count(tree) == len(FLAT)


def test_orphans_become_top_level_and_bad_entries_skipped():
    tree = build_tree([c("x", "missing"), c("y"), {"text": "no id"}])
    assert set(ids(tree)) == {"x", "y"}


def test_depth_zero_is_top_level_only_ranked_by_likes():
    out = trim(build_tree(FLAT), top=10, depth=0)
    assert max_depth(out) == 0
    assert ids(out) == ["b", "a", "c"]


def test_top_larger_than_available_keeps_everything():
    out = trim(build_tree(FLAT), top=100, depth=10)
    assert ids(out) == ["b", "a", "c"]
    assert count(out) == len(FLAT)


def test_deep_tree_cut_at_depth():
    out = trim(build_tree(FLAT), top=1, depth=1, platform_sorted=True)
    assert ids(out) == ["a"]
    assert ids(out[0]["replies"]) == ["a2", "a1"]  # replies ranked by likes
    assert all(r["replies"] == [] for r in out[0]["replies"])
    assert max_depth(trim(build_tree(FLAT), top=3, depth=2)) == 2
    assert max_depth(trim(build_tree(FLAT), top=3, depth=3)) == 3


def test_platform_order_kept_when_platform_sorted():
    out = trim(build_tree(FLAT), top=2, depth=0, platform_sorted=True)
    assert ids(out) == ["a", "b"]


def test_max_replies_caps_each_thread():
    out = trim(build_tree(FLAT), top=3, depth=3, max_replies=1)
    a = next(n for n in out if n["id"] == "a")
    assert ids(a["replies"]) == ["a2"]
    assert trim(build_tree(FLAT), top=3, depth=3, max_replies=0)[0]["replies"] == []


def test_empty_and_zero_top():
    assert trim([], top=5, depth=2) == []
    assert trim(build_tree(FLAT), top=0, depth=2) == []
    assert max_depth([]) == -1


def test_trim_does_not_mutate_input():
    tree = build_tree(FLAT)
    trim(tree, top=1, depth=0)
    assert count(tree) == len(FLAT)


@pytest.mark.parametrize(
    "kw", [{"top": -1, "depth": 0}, {"top": 1, "depth": -1}, {"top": 1, "depth": 0, "max_replies": -1}]
)
def test_negative_rejected(kw):
    with pytest.raises(ValueError):
        trim([], **kw)


def test_to_tree_accepts_flat_and_nested():
    assert to_tree(FLAT) == build_tree(FLAT)
    nested = [{"id": 1, "likes": 4, "replies": [{"id": 2, "like_count": 1, "replies": [{"text": "no id"}]}]}]
    tree = to_tree(nested)
    assert tree[0]["id"] == "1" and tree[0]["likes"] == 4
    assert tree[0]["replies"][0]["likes"] == 1 and tree[0]["replies"][0]["replies"] == []
    assert max_depth(trim(tree, top=5, depth=5)) == 1


def test_comment_options_validation():
    with pytest.raises(ValueError):
        CommentOptions(depth=-1)


def test_score_is_likes_plus_replies():
    from lss.fetch.comments import score

    assert score({"likes": 3, "reply_count": 4, "replies": []}) == 7  # platform count wins
    assert score({"likes": 3, "reply_count": None, "replies": [{}, {}]}) == 5  # else replies received
    assert score({"likes": None, "replies": []}) == 0


def test_platform_reply_count_beats_received():
    tree = to_tree([{"id": 1, "likes": 1, "child_comment_count": 9, "replies": [{"id": 2}]}])
    assert tree[0]["reply_count"] == 9 and tree[0]["replies"][0]["reply_count"] == 0
    flat = to_tree([{"id": "a", "parent": "root"}, {"id": "b", "parent": "a"}, {"id": "c", "parent": "a"}])
    assert flat[0]["reply_count"] == 2


def test_ranking_by_score_replies_count_and_ties_older_first():
    raw = [
        {"id": "liked", "likes": 5, "timestamp": 30, "replies": []},
        {"id": "talked", "likes": 1, "timestamp": 40, "reply_count": 6, "replies": []},  # score 7
        {"id": "tie_new", "likes": 2, "timestamp": 20, "replies": []},
        {"id": "tie_old", "likes": 2, "timestamp": 10, "replies": []},
        {"id": "tie_nots", "likes": 2, "replies": []},  # no timestamp: after dated ties
    ]
    assert [n["id"] for n in trim(to_tree(raw), top=5, depth=0)] == [
        "talked",
        "liked",
        "tie_old",
        "tie_new",
        "tie_nots",
    ]


def test_replies_ranked_by_same_score():
    raw = [
        {
            "id": "p",
            "replies": [
                {"id": "r_likes", "likes": 3, "timestamp": 1},
                {
                    "id": "r_thread",
                    "likes": 0,
                    "timestamp": 2,
                    "replies": [{"id": "x"}, {"id": "y"}, {"id": "z"}, {"id": "w"}],
                },
                {"id": "r_old", "likes": 3, "timestamp": 0},
            ],
        }
    ]
    tree = trim(to_tree(raw), top=1, depth=1, platform_sorted=True)
    assert [r["id"] for r in tree[0]["replies"]] == ["r_thread", "r_old", "r_likes"]


def test_pool_sizes():
    assert CommentOptions(top=5).pool == 25
    assert CommentOptions(top=5, pool_factor=2).pool == 10
    assert CommentOptions(top=200, max_pool=500).pool == 500  # capped
    assert CommentOptions(top=800, max_pool=500).pool == 800  # never below top
    assert CommentOptions(top=0).pool == 0
    assert CommentOptions(max_replies=3).reply_pool() == 15
    assert CommentOptions(max_replies=None).reply_pool() is None
    with pytest.raises(ValueError):
        CommentOptions(pool_factor=0)
