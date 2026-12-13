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
    assert set(tree[0]) == {"id", "author", "text", "likes", "timestamp", "replies"}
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
