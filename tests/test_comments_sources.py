"""TikTok web comment source on synthetic fixtures (no network, no real comments)."""

import urllib.parse

import pytest

from lss.fetch.comments_sources import tiktok_web as tw


def raw(cid, text="t", likes=0, ts=1700000000, total=0, to="0", user="u"):
    return {
        "cid": cid,
        "text": text,
        "digg_count": likes,
        "create_time": ts,
        "reply_comment_total": total,
        "reply_id": "0",
        "reply_to_reply_id": to,
        "user": {"unique_id": user, "nickname": user.upper()},
    }


class FakeApi:
    """Serves pages from {('list', video) | ('reply', cid): [comments...]} like the web endpoints."""

    def __init__(self, data, page=2):
        self.data, self.page, self.calls = data, page, []

    def __call__(self, url):
        self.calls.append(url)
        parts = urllib.parse.urlsplit(url)
        q = dict(urllib.parse.parse_qsl(parts.query))
        key = ("reply", q["comment_id"]) if parts.path.endswith("/reply/") else ("list", q["aweme_id"])
        items = self.data.get(key, [])
        cur = int(q["cursor"])
        chunk = items[cur : cur + self.page]
        more = int(cur + self.page < len(items))
        return {"status_code": 0, "comments": chunk, "cursor": cur + len(chunk), "has_more": more}


def test_flag_off_by_default():
    assert not tw.is_enabled({})
    assert tw.is_enabled({tw.ENABLE_ENV: "1"})
    assert not tw.is_enabled({tw.ENABLE_ENV: "0"})


def test_node_shape():
    [n] = tw.build_tree([raw("1", "hi", likes=5, user="alice")], {})
    assert n == {"id": "1", "author": "alice", "text": "hi", "likes": 5, "timestamp": 1700000000, "replies": []}


def test_tree_rebuilt_from_reply_to_reply_id():
    top = [raw("1", total=4)]
    thread = [raw("a"), raw("b", to="a"), raw("c", to="b"), raw("d", to="missing")]
    [root] = tw.build_tree(top, {"1": thread})
    assert [r["id"] for r in root["replies"]] == ["a", "d"]  # unknown target falls back to the top-level comment
    assert root["replies"][0]["replies"][0]["id"] == "b"
    assert root["replies"][0]["replies"][0]["replies"][0]["id"] == "c"


def test_duplicates_dropped_and_self_reference_safe():
    [root] = tw.build_tree([raw("1"), raw("1")], {"1": [raw("a"), raw("a"), raw("s", to="s")]})
    assert [r["id"] for r in root["replies"]] == ["a", "s"]


def test_fetch_pages_until_top_and_keeps_order():
    api = FakeApi({("list", "v"): [raw(str(i), likes=100 - i) for i in range(7)]})
    tree = tw.fetch_comments("v", top=5, depth=0, get_json=api)
    assert [n["id"] for n in tree] == ["0", "1", "2", "3", "4"]
    assert len(api.calls) == 3  # 2 + 2 + 2 per page, stops once 5 are in hand
    assert all("/reply/" not in u for u in api.calls)  # depth 0: no reply requests


def test_fetch_top_larger_than_available():
    api = FakeApi({("list", "v"): [raw("1"), raw("2"), raw("3")]})
    assert [n["id"] for n in tw.fetch_comments("v", top=50, depth=0, get_json=api)] == ["1", "2", "3"]


def test_fetch_replies_only_for_threads_with_replies():
    api = FakeApi(
        {
            ("list", "v"): [raw("1", total=3), raw("2", total=0)],
            ("reply", "1"): [raw("a"), raw("b", to="a"), raw("c")],
        }
    )
    tree = tw.fetch_comments("v", top=2, depth=2, get_json=api, max_replies_per_comment=2)
    assert [r["id"] for r in tree[0]["replies"]] == ["a"] and tree[0]["replies"][0]["replies"][0]["id"] == "b"
    assert tree[1]["replies"] == []
    assert not any("comment_id=2" in u for u in api.calls)


def test_top_zero_makes_no_requests():
    api = FakeApi({})
    assert tw.fetch_comments("v", top=0, depth=3, get_json=api) == []
    assert api.calls == []


def test_api_error_status_raises():
    def bad(url):
        return {"status_code": 5, "status_msg": "blocked"}

    with pytest.raises(RuntimeError, match="status 5"):
        tw.fetch_comments("v", top=1, depth=0, get_json=bad)
