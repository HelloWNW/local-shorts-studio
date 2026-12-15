"""Review: approve, reject, crashes in between, media with Range, the library and the system snapshot."""

import hashlib
import json
import threading
import urllib.error
import urllib.request

import pytest

from lss.orchestrator.http import byte_range, make_server
from lss.orchestrator.runner import write_json
from lss.orchestrator.service import Orchestrator
from lss.orchestrator.store import JobStore
from lss.review.library import Library, LibraryError
from lss.review.service import Reviews
from lss.review.system import SystemStatus
from orchestrator_fakes import make_runner, run_job

VIDEO = bytes(range(256)) * 40
SNAPSHOT = {"id": "cats", "name": "Cats", "status": "active", "version": 3, "fit": {"description": "cats"}, "edit": {}}


class Clock:
    now = 1_800_000_000.0

    def __call__(self):
        self.now += 1
        return self.now


@pytest.fixture
def env(tmp_path):
    (tmp_path / "jobs").mkdir()
    (tmp_path / "library").mkdir()
    store = JobStore(tmp_path / "jobs" / "q.sqlite3", clock=Clock())
    return Reviews(store, tmp_path / "jobs", Library(tmp_path / "library"))


def finished(reviews, job_id="j1", class_id="cats"):
    d = reviews.jobs_dir / job_id
    for folder in ("src", "out"):
        (d / folder).mkdir(parents=True)
    (d / "src" / "video.mp4").write_bytes(b"source")
    write_json(d / "src" / "meta.json", {"webpage_url": "https://v.example/1", "uploader": "u", "platform": "tiktok"})
    (d / "out" / "final.mp4").write_bytes(VIDEO)
    (d / "out" / "thumb.jpg").write_bytes(b"jpg")
    write_json(d / "classify" / "class_snapshot.json", SNAPSHOT)
    clip = {"title": "T", "file": "out/final.mp4", "thumbnail": "out/thumb.jpg", "subtitles": "1\nhi\n"}
    write_json(
        d / "result.json",
        {"class_id": class_id, "class_version": 3, "title": "T", "hashtags": ["cat"], "clips": [clip]},
    )
    reviews.store.create(job_id, {"url": "https://v.example/1", "target_lang": "ja"})
    now = reviews.store.clock()
    reviews.store.update(job_id, status="succeeded", review="pending", class_id=class_id, finished_at=now)
    return d


def approve_now(env, job_id="j1"):
    """Approve and wait for the background copy."""
    assert env.decide(job_id, "approve")["review"] in ("approving", "approved")
    assert env.wait()
    return env._answer(env.store.require(job_id))


def code(call, *args):
    with pytest.raises(Exception) as e:
        call(*args)
    return e.value.code


# ---------- decisions ----------
def test_approve_moves_to_the_library_without_the_source(env):
    d = finished(env)
    out = approve_now(env)
    folder = env.library.root / out["library_path"]
    assert out["review"] == "approved" and folder.parent.name == "cats" and folder.name.endswith("_j1")
    assert {p.name for p in folder.iterdir()} == {"final.mp4", "thumb.jpg", "subtitles.srt", "metadata.json"}
    assert (folder / "final.mp4").read_bytes() == VIDEO and not d.exists()
    meta = json.loads((folder / "metadata.json").read_text())
    assert meta["source_url"] == "https://v.example/1" and meta["platform"] == "tiktok" and meta["hashtags"] == ["cat"]
    assert meta["youtube"]["status"] == "mock_held" and meta["files"]["final.mp4"]["size"] == len(VIDEO)
    assert env.decide("j1", "approve") == out  # repeating it is safe
    result = env.result(env.store.require("j1"))  # still answers, from the library
    assert result["title"] == "T" and result["class_snapshot"]["version"] == 3
    assert [h["status"] for h in result["history"]] == ["approving", "approved"]
    assert code(env.decide, "j1", "reject", "late") == "already_approved"


def test_reject_needs_a_reason_and_keeps_the_files(env):
    d = finished(env)
    assert code(env.decide, "j1", "reject", "  ") == "reason_required"
    out = env.decide("j1", "reject", "wrong cut")
    assert out["review"] == "rejected" and out["review_reason"] == "wrong cut"
    assert (d / "src" / "video.mp4").is_file()
    assert approve_now(env)["review_reason"] is None  # the owner changed their mind
    history = env.store.require("j1")["history"]
    assert [(h["status"], h.get("reason")) for h in history] == [
        ("rejected", "wrong cut"),
        ("approving", None),
        ("approved", None),
    ]


def test_only_finished_jobs_can_be_reviewed(env):
    env.store.create("j2", {})
    assert code(env.decide, "j2", "approve") == "not_reviewable"
    assert code(env.decide, "nope", "approve") == "job_not_found"
    (finished(env) / "out" / "final.mp4").unlink()
    assert code(env.decide, "j1", "approve") == "video_missing"


def test_unmounted_library_deletes_nothing(env):
    d = finished(env)
    env.library.root.rmdir()
    out = approve_now(env)
    assert out["review"] == "pending" and "library folder is not available" in out["review_error"]
    assert (d / "src" / "video.mp4").is_file()
    assert not env.library.root.exists()


def test_a_bad_copy_is_not_accepted(env, monkeypatch):
    d = finished(env)
    monkeypatch.setattr("lss.review.library.shutil.copyfile", lambda a, b: b.write_bytes(b"x" * len(VIDEO)))
    assert "differs" in approve_now(env)["review_error"]
    assert (d / "out" / "final.mp4").is_file() and not list(env.library.root.iterdir())


class Crash(BaseException):
    """The process died here."""


def crash(*a, **k):
    raise Crash


def restarted(env):
    return Reviews(env.store, env.jobs_dir, Library(env.library.root))


def test_crash_before_the_store_is_written(env, monkeypatch):
    """The copy is complete but not recorded: still pending, and approving again leaves one folder."""
    d = finished(env)
    monkeypatch.setattr(env, "_settle", crash)
    with pytest.raises(Crash):
        env.approve("j1")
    again = restarted(env)
    again.recover()
    assert d.is_dir() and again.store.require("j1")["review"] == "pending"
    again.store.clock.now += 86400  # another day, another folder name
    again.approve("j1")
    assert len(again.library.find("j1")) == 1 and not d.exists()


def test_crash_before_and_during_the_delete(env, monkeypatch):
    d, d2 = finished(env), finished(env, "j2")
    monkeypatch.setattr(env, "_discard", crash)
    for job in ("j1", "j2"):
        with pytest.raises(Crash):
            env.approve(job)
    d2.rename(env.jobs_dir / ".trash-j2")  # j2 got as far as the rename
    (env.library.root / ".tmp-j9").mkdir()
    again = restarted(env)
    again.recover()
    assert not d.exists() and not list(env.jobs_dir.glob(".trash-*")) and not list(env.library.root.glob(".tmp-*"))
    assert again.result(again.store.require("j1"))["title"] == "T"


def test_recover_keeps_the_job_if_the_library_copy_is_gone(env, monkeypatch):
    d = finished(env)
    monkeypatch.setattr(env, "_discard", lambda row: None)
    env.approve("j1")
    env.library.remove("j1")
    restarted(env).recover()
    assert (d / "out" / "final.mp4").is_file()


def test_a_rerun_during_the_copy_wins(env, monkeypatch):
    d, add = finished(env), env.library.add

    def slow_add(*args):
        path = add(*args)
        env.store.update("j1", status="queued", review=None)
        return path

    monkeypatch.setattr(env.library, "add", slow_add)
    assert code(env.approve, "j1") == "changed"
    assert d.is_dir() and env.library.find("j1") == []
    env.store.update("j1", status="succeeded", review="pending")  # the same in the background
    assert env.decide("j1", "approve")["review"] == "approving" and env.wait()
    row = env.store.require("j1")
    assert (row["status"], row["review"]) == ("queued", None) and d.is_dir() and env.library.find("j1") == []


def test_approve_answers_at_once_and_copies_in_the_background(env, monkeypatch):
    d, add, go = finished(env), env.library.add, threading.Event()

    def slow_add(*args):
        assert go.wait(10)
        return add(*args)

    monkeypatch.setattr(env.library, "add", slow_add)
    write_json(d / "job.json", {"job_id": "j1"})
    out = env.decide("j1", "approve")
    assert out["review"] == "approving" and out["library_path"] is None
    assert env.decide("j1", "approve")["review"] == "approving"  # repeating it starts nothing new
    assert code(env.decide, "j1", "reject", "no") == "approving"
    assert json.loads((d / "job.json").read_text())["review"] == "approving"
    assert env.page(status="approving")["total"] == 1 and (d / "out" / "final.mp4").is_file()
    go.set()
    assert env.wait()
    row = env.store.require("j1")
    assert row["review"] == "approved" and row["library_path"] and not d.exists()
    assert [h["status"] for h in row["history"]] == ["approving", "approved"]


def test_a_failed_copy_goes_back_to_pending_and_can_be_approved_again(env, monkeypatch):
    d, add = finished(env), env.library.add
    monkeypatch.setattr(env.library, "add", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    write_json(d / "job.json", {"job_id": "j1"})
    out = approve_now(env)
    assert out["review"] == "pending" and "could not be written" in out["review_error"]
    history = env.store.require("j1")["history"]
    assert [h["status"] for h in history] == ["approving", "pending"] and "could not" in history[-1]["error"]
    assert json.loads((d / "job.json").read_text())["review"] == "pending"
    entry = env.page()["classes"][0]["videos"][0]
    assert entry["review_error"] == out["review_error"] and d.is_dir()
    monkeypatch.setattr(env.library, "add", add)
    out = approve_now(env)
    assert (out["review"], out["review_error"]) == ("approved", None) and not d.exists()


def test_a_restart_finishes_an_interrupted_background_copy(env):
    d = finished(env)
    env.store.settle_review(env.store.require("j1"), "approving")  # the process died before the copy
    again = restarted(env)
    again.recover()
    assert again.wait() and again.store.require("j1")["review"] == "approved" and not d.exists()


@pytest.mark.parametrize("bad", ["../up", "a/b", "Cats", "."])
def test_class_ids_cannot_leave_the_library(env, bad):
    with pytest.raises(LibraryError):
        env.library.add("j1", bad, {}, {}, {}, 0)


# ---------- delivery ----------
def test_delivery_is_checked_recorded_once_and_deletes_nothing(env):
    d = finished(env)
    write_json(d / "job.json", {"job_id": "j1"})
    sha = hashlib.sha256(VIDEO).hexdigest()
    entry = env.page()["classes"][0]["videos"][0]
    assert (entry["sha256"], entry["size_bytes"], entry["delivered"]) == (sha, len(VIDEO), False)
    assert code(env.deliver, "j1", "0" * 64) == "checksum_mismatch"
    assert env.store.require("j1")["delivered_at"] is None
    first = env.deliver("j1", sha.upper())
    assert first["delivered"] is True and env.deliver("j1", sha) == first
    assert (d / "src" / "video.mp4").is_file() and (d / "out" / "final.mp4").is_file()
    assert json.loads((d / "job.json").read_text())["delivered_at"] == first["delivered_at"]
    env.approve("j1")
    result = env.result(env.store.require("j1"))
    assert result["delivered"] is True and result["sha256"] == sha
    assert [h["status"] for h in result["history"]] == ["delivered", "approved"]


def test_a_new_render_has_to_be_delivered_again(tmp_path):
    def render(content):
        def work(ctx):
            (ctx.dir / "out").mkdir(exist_ok=True)
            (ctx.dir / "out" / "final.mp4").write_bytes(content)

        return work

    runner = make_runner(tmp_path)
    runner.stages.plan["render"] = [render(b"one"), render(b"two")]
    row = run_job(runner)
    assert row["video_sha256"] == hashlib.sha256(b"one").hexdigest() and row["video_size"] == 3
    runner.store.deliver("j1", row["video_sha256"])
    runner.store.update("j1", status="queued", done=[])
    row = runner.run(runner.store.claim_next())
    assert row["video_sha256"] == hashlib.sha256(b"two").hexdigest() and row["delivered_at"] is None
    assert [h["status"] for h in row["history"]] == ["pending", "delivered", "pending"]


# ---------- list ----------
def test_pages_are_newest_first_and_grouped(env):
    for i in range(5):
        finished(env, f"j{i}", "dogs" if i == 3 else "cats")
    env.decide("j0", "reject", "no")
    page = env.page(limit=2)
    assert [(g["class_id"], g["count"]) for g in page["classes"]] == [("cats", 3), ("dogs", 1)] and page["total"] == 4
    seen = [v["job_id"] for g in page["classes"] for v in g["videos"]]
    rest = env.page(limit=2, cursor=page["next_cursor"])
    assert seen == ["j4", "j3"] and [v["job_id"] for v in rest["classes"][0]["videos"]] == ["j2", "j1"]
    assert rest["next_cursor"] is None
    video = env.page(status="rejected")["classes"][0]["videos"][0]
    assert video["review_reason"] == "no" and video["source_url"] == "https://v.example/1" and video["uploader"] == "u"
    assert video["class_snapshot"] == {
        "id": "cats", "name": "Cats", "status": "active", "version": 3, "description": "cats",
    }  # fmt: skip
    assert env.page(status=None, class_id="dogs")["total"] == 1
    assert code(lambda: env.page(cursor="1;drop")) == "bad_cursor"


# ---------- HTTP ----------
@pytest.fixture
def api(tmp_path):
    runner = make_runner(tmp_path)
    (tmp_path / "library").mkdir()
    orch = Orchestrator(runner.store, runner, library_dir=tmp_path / "library", idle_sec=0.02)
    server = make_server("orchestrator", orch.route, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", orch.reviews
    server.shutdown()
    server.server_close()


def http(url, *, method="GET", body=None, **headers):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def test_media_ranges(api):
    base, reviews = api
    finished(reviews)
    url = f"{base}/jobs/j1/media/final.mp4"
    status, headers, data = http(url)
    assert status == 200 and data == VIDEO and headers["Accept-Ranges"] == "bytes"
    assert headers["Content-Type"] == "video/mp4"
    status, headers, data = http(url, Range="bytes=100-199")
    assert (status, data) == (206, VIDEO[100:200]) and headers["Content-Range"] == f"bytes 100-199/{len(VIDEO)}"
    assert http(url, Range="bytes=-5")[2] == VIDEO[-5:]
    assert http(url, Range="bytes=10000-")[2] == VIDEO[10000:]
    status, headers, _ = http(url, Range=f"bytes={len(VIDEO)}-")
    assert status == 416 and headers["Content-Range"] == f"bytes */{len(VIDEO)}"
    status, headers, data = http(url, method="HEAD")
    assert status == 200 and data == b"" and headers["Content-Length"] == str(len(VIDEO))


@pytest.mark.parametrize(
    "header,expected",
    [(None, None), ("bytes=0-0", (0, 0)), ("bytes=5-999", (5, 9)), ("bytes=-99", (0, 9)), ("bytes=0-1,3-4", None),
     ("bytes=7-3", None), ("lines=1-2", None), ("bytes=-", None)],
)  # fmt: skip
def test_byte_range(header, expected):
    assert byte_range(header, 10) == expected


def test_media_follows_the_review_and_refuses_everything_else(api, tmp_path):
    base, reviews = api
    finished(reviews)
    (tmp_path / "secret.txt").write_text("s")
    for path in (
        "/jobs/j1/media/job.json", "/jobs/j1/media/../result.json", "/jobs/j1/media/..%2f..%2fsecret.txt",
        "/jobs/../media/final.mp4", "/jobs/%2e%2e/media/final.mp4", "/jobs/nope/media/final.mp4",
        "/library/../secret.txt", "/library/cats/../../secret.txt", "/library/cats/2026-01-01_x/secret.txt",
        "/library/cats/%2e%2e/final.mp4", "/library//etc/passwd",
    ):  # fmt: skip
        assert http(base + path)[0] == 404, path
    status, _, data = http(f"{base}/jobs/j1/review", method="POST", body={"decision": "approve"})
    assert status == 200 and json.loads(data)["review"] == "approving"
    assert reviews.wait()
    status, _, data = http(f"{base}/jobs/j1/media/final.mp4")
    moved = json.loads(data)
    assert status == 404 and moved["error"]["code"] == "moved_to_library"
    assert http(base + moved["library"], Range="bytes=0-9")[::2] == (206, VIDEO[:10])
    assert json.loads(http(f"{base}/jobs/j1/result")[2])["review"] == "approved"


def test_a_symlink_does_not_lead_out(api, tmp_path):
    base, reviews = api
    d = finished(reviews)
    outside = tmp_path.parent / f"{tmp_path.name}-outside.mp4"
    outside.write_bytes(b"outside")
    (d / "out" / "final.mp4").unlink()
    (d / "out" / "final.mp4").symlink_to(outside)
    assert http(f"{base}/jobs/j1/media/final.mp4")[0] == 404


def test_review_and_list_routes(api):
    base, reviews = api
    finished(reviews)
    url = f"{base}/jobs/j1/review"
    assert http(url, method="POST", body={"decision": "reject"})[0] == 400
    assert http(url, method="POST", body={"decision": "maybe"})[0] == 400
    assert http(url, method="POST", body={"decision": "reject", "reason": "dull"})[0] == 200
    assert json.loads(http(f"{base}/reviews")[2])["total"] == 0
    assert http(f"{base}/jobs/j1/delivery", method="POST", body={"sha256": "x"})[0] == 400
    assert http(f"{base}/jobs/j1/delivery", method="POST", body={"sha256": "0" * 64})[0] == 409
    assert json.loads(http(f"{base}/reviews?status=all&class_id=cats&limit=5")[2])["total"] == 1
    for query in ("status=x", "limit=51", "class_id=../x", "surprise=1", "cursor=x"):
        assert http(f"{base}/reviews?{query}")[0] == 400, query


def test_a_finished_job_waits_for_review(tmp_path):
    row = run_job(make_runner(tmp_path))
    assert row["review"] == "pending" and [h["status"] for h in row["history"]] == ["pending"]
    assert json.loads((tmp_path / "j1" / "job.json").read_text())["review"] == "pending"


# ---------- system ----------
class FakeHost:
    def read(self):
        return {"cpu_pct": 5}


def test_system_snapshot(env):
    env.store.create("j1", {})
    env.store.update("j1", status="running", stage="asr", stage_started_at=90.0)
    asked, now = [], [100.0]

    def broker(url):
        asked.append(url)
        lease = {"owner": "asr", "purpose": "whisper", "state": "active", "busy": True}
        gpu = {"uuid": "GPU-00000000", "util_pct": 40, "used_mb": 10, "total_mb": 20, "leases": [lease]}
        return {"gpus": {"gpu1": gpu}, "sampled_at": 99.0}

    system = SystemStatus(
        env.store, env.jobs_dir, broker_url="http://b", host=FakeHost(), broker=broker, clock=lambda: now[0]
    )
    out = system.read()
    assert out["generated_at"] == 100.0 and out["stale"] is False and out["queue"] == {"running": 1}
    assert out["running"][0]["stage"] == "asr" and out["running"][0]["elapsed_sec"] == 10.0
    models = [{"label": "Whisper", "role": "speech", "busy": True}]
    assert out["gpus"] == [{"id": "gpu1", "util_pct": 40, "vram_used_mb": 10, "vram_total_mb": 20, "models": models}]
    assert "GPU-0" not in json.dumps(out)
    system.read()
    assert len(asked) == 1  # cached
    now[0] = 140.0
    assert system.read()["stale"] is True


def test_system_snapshot_without_a_broker(env):
    def broken(url):
        raise OSError("http://internal")

    out = SystemStatus(env.store, env.jobs_dir, broker_url="http://b", host=FakeHost(), broker=broken).read()
    assert out["stale"] is True and out["gpus"] == [] and "internal" not in out["errors"][0]
