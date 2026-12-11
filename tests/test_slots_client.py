import json

import pytest

from lss.slots.client import LlamaClient, SlotError, image_part, user_message
from slots_fake import TIMINGS, FakeLlama


@pytest.fixture
def fake():
    with FakeLlama(["text", "vlm"]) as f:
        yield f


def test_health(fake):
    c = LlamaClient(fake.url)
    assert c.health() is True
    fake.health_status = 503
    assert c.health() is False


def test_health_unreachable():
    assert LlamaClient("http://127.0.0.1:9", timeout=0.5).health() is False


def test_models_load_unload(fake):
    c = LlamaClient(fake.url)
    assert {m.id: m.status for m in c.models()} == {"text": "unloaded", "vlm": "unloaded"}
    c.load("text")
    assert c.loaded() == ["text"]
    c.unload("text")
    assert c.loaded() == []


def test_load_unknown_model_raises(fake):
    with pytest.raises(SlotError, match="not found"):
        LlamaClient(fake.url).load("nope")


def test_wait_loaded_polls_until_loaded(fake):
    fake.load_polls = 3
    c = LlamaClient(fake.url)
    c.load("vlm")
    c.wait_loaded("vlm", timeout=5, poll=0)
    assert fake.loaded() == ["vlm"]


def test_wait_loaded_times_out(fake):
    fake.load_polls = 10_000
    c = LlamaClient(fake.url)
    c.load("vlm")
    with pytest.raises(SlotError, match="timed out"):
        c.wait_loaded("vlm", timeout=0.05, poll=0.01)


def test_wait_loaded_reports_failed_load(fake):
    c = LlamaClient(fake.url)
    fake.models["vlm"] = "failed"
    with pytest.raises(SlotError, match="failed"):
        c.wait_loaded("vlm", timeout=1, poll=0)


def test_not_router_mode():
    with FakeLlama(router=False) as f, pytest.raises(SlotError, match="router"):
        LlamaClient(f.url).models()


def test_chat_json_schema(fake):
    c = LlamaClient(fake.url)
    c.load("text")
    schema = {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]}
    r = c.chat([user_message("give json")], model="text", json_schema=schema, max_tokens=64)
    assert r.json()["title"] == "ok"
    assert r.timings == TIMINGS
    assert r.model == "text"
    body = fake.calls("/v1/chat/completions")[-1]
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == schema
    assert body["max_tokens"] == 64 and body["temperature"] == 0.0 and body["stream"] is False


def test_chat_image_input(fake):
    c = LlamaClient(fake.url)
    c.load("vlm")
    r = c.chat([user_message("describe", images=[b"\x89PNG..."])], model="vlm")
    assert "red" in r.content
    part = fake.calls("/v1/chat/completions")[-1]["messages"][0]["content"][1]
    assert part["type"] == "image_url"
    assert part["image_url"]["url"].startswith("data:image/png;base64,")


def test_chat_error_surfaces_server_message(fake):
    with pytest.raises(SlotError, match="not loaded"):
        LlamaClient(fake.url).chat([user_message("hi")], model="text")


def test_chat_result_json_error(fake):
    c = LlamaClient(fake.url)
    c.load("text")
    r = c.chat([user_message("plain")], model="text")
    with pytest.raises(json.JSONDecodeError):
        r.json()


def test_image_part_mime():
    assert image_part(b"x", "image/jpeg")["image_url"]["url"] == "data:image/jpeg;base64,eA=="
