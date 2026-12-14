"""The class, held and rerun tools of the gateway against the real orchestrator routes."""

import threading

import pytest
from starlette.testclient import TestClient

from lss.classes import ClassStore
from lss.mcp_gateway.auth import Authenticator
from lss.mcp_gateway.server import orchestrator_client
from lss.mcp_gateway.service import build_app
from lss.orchestrator.http import make_server
from lss.orchestrator.service import Orchestrator
from orchestrator_fakes import make_runner, run_job
from test_mcp_review import HOST, TOKEN, ok, tool
from test_orchestrator_classes import ClassyStages


@pytest.fixture
def orch(tmp_path):
    (tmp_path / "jobs").mkdir()
    runner = make_runner(tmp_path / "jobs", ClassyStages(ClassStore(tmp_path / "classes")))
    return Orchestrator(runner.store, runner, library_dir=tmp_path / "library")


@pytest.fixture
def client(orch):
    server = make_server("orchestrator", orch.route, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    call = orchestrator_client(f"http://127.0.0.1:{server.server_address[1]}")
    with TestClient(build_app(Authenticator(bearer_token=TOKEN), call, HOST), base_url=f"https://{HOST}") as c:
        yield c
    server.shutdown()
    server.server_close()


def test_from_a_held_video_to_a_review(orch, client):
    run_job(orch.runner)
    assert ok(client, "get_status", job_id="j1")["status"] == "out_of_class"
    (held,) = ok(client, "list_held")["held"]
    want = held["expected_class"]
    new = ok(client, "add_class", class_id=want["id"], name=want["name"], description=want["description"])
    assert new["status"] == "draft" and new["rechecking"] == ["j1"]
    orch.scheduler.drain(orch.store.claim_next)

    (group,) = ok(client, "list_reviews")["classes"]
    assert group["class_id"] == "dogs" and group["videos"][0]["job_id"] == "j1"
    edit = {"prompts": {"persona": "dry"}}
    assert ok(client, "update_class", class_id="dogs", status="active", edit=edit)["version"] == 2
    got = ok(client, "get_class", class_id="dogs")
    assert got["fit"]["description"] == want["description"] and got["effective"]["prompts"]["persona"] == "dry"
    assert [c["id"] for c in ok(client, "list_classes")["classes"]] == ["cats", "dogs"]

    assert ok(client, "rerun_job", job_id="j1", class_id="cats")["status"] == "queued"
    assert ok(client, "list_reviews")["classes"] == []
    orch.scheduler.drain(orch.store.claim_next)
    assert ok(client, "get_result", job_id="j1")["class_id"] == "cats"


def test_mistakes_are_explained(client):
    assert "exists" in str(tool(client, "add_class", class_id="cats", name="Cats", description="x"))
    out = tool(client, "update_class", class_id="cats", edit={"subtitles": {"primary": "red"}})
    assert out["isError"] and "primary" in str(out)
