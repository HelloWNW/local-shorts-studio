from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from lss.config import Config, load_config
from lss.slots.check import DEMO_SCHEMA, run_check
from lss.slots.client import SlotError, user_message
from lss.slots.compose import STRATA_TEXT_OVERLAY
from lss.slots.manager import SlotManager
from lss.slots.schema import validate
from lss.slots.strata import API_KEY_ENV, StrataClient
from slots_fake import STRATA_MODEL, FakeLlama, FakeStrata

ROOT = Path(__file__).resolve().parents[1]
GOOD = '{"title":"a","score":1,"tags":[]}'
ASK = [user_message("hi")]


def _cfg(**changes) -> Config:
    data = {
        "gpus": {
            f"gpu{i}": {"uuid": f"GPU-00000000-0000-0000-0000-{i:012d}", "slot": f"llm-{s}"} for i, s in enumerate("ab")
        },
        "placement": {"text_llm": ["gpu0", "gpu1"], "vlm": ["gpu1", "gpu0"], "asr": ["cpu"]},
        "models": {
            "text_llm": {"file": "text-llm/model.gguf"},
            "vlm": {"file": "vlm/model.gguf", "mmproj": "vlm/mmproj.gguf"},
        },
        "slots": {"text_backend": "strata"},
    }
    return Config.model_validate({**data, **changes})


@pytest.fixture
def strata(monkeypatch):
    with FakeStrata() as f:
        monkeypatch.setenv(API_KEY_ENV, f.key)
        yield f


def _client(f: FakeStrata) -> StrataClient:
    return StrataClient(f.url, api_key=f.key)


# --- config ------------------------------------------------------------------------------------


def test_llamacpp_is_the_default():
    cfg = load_config(ROOT / "config" / "config.example.yaml")
    assert cfg.slots.text_backend == "llamacpp"
    assert type(SlotManager(cfg, {"llm-a": "http://x"}).client("llm-a")) is not StrataClient


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"placement": {"text_llm": ["gpu1"], "vlm": ["gpu1"], "asr": ["cpu"]}}, "must lead placement.text_llm"),
        ({"placement": {"text_llm": ["gpu0"], "vlm": ["gpu0"], "asr": ["cpu"]}}, "in placement.vlm"),
        ({"models": {"text_llm": {"file": "a.gguf", "mmproj": "m.gguf"}, "combined": True}}, "combined"),
    ],
)
def test_config_rejects_setups_strata_cannot_serve(changes, message):
    with pytest.raises(ValidationError, match=message):
        _cfg(**changes)


# --- client ------------------------------------------------------------------------------------


def test_key_is_required_and_sent(strata):
    assert _client(strata).chat(ASK).content == "hello"
    with pytest.raises(SlotError, match="HTTP 401"):
        StrataClient(strata.url).chat(ASK)


def test_load_and_unload(strata):
    c = _client(strata)
    c.unload(STRATA_MODEL)
    assert c.loaded() == []
    c.load(STRATA_MODEL)
    assert c.loaded() == [STRATA_MODEL]


@pytest.mark.parametrize("bad", ['{"title":"a"}', "no json", (502, "model did not return valid JSON")])
def test_bad_json_reply_is_retried_with_some_temperature(strata, bad):
    strata.replies = [bad, GOOD]
    assert _client(strata).chat(ASK, json_schema=DEMO_SCHEMA).json()["title"] == "a"
    assert [b["temperature"] for b in strata.calls("/v1/chat/completions")] == [0.0, 0.3]


def test_json_retries_are_bounded(strata):
    strata.replies = ['{"title":"a"}'] * 5
    with pytest.raises(SlotError, match="after 3 tries.*score"):
        _client(strata).chat(ASK, json_schema=DEMO_SCHEMA)
    assert len(strata.calls("/v1/chat/completions")) == 3


@pytest.mark.parametrize(
    "error", [(502, "structured output was incomplete (finish_reason=length)"), (503, "engine died"), (400, "bad")]
)
def test_other_errors_are_not_retried(strata, error):
    strata.replies = [error, GOOD]
    with pytest.raises(SlotError, match=f"HTTP {error[0]}"):
        _client(strata).chat(ASK, json_schema=DEMO_SCHEMA)


def test_validate_checks_array_length():
    schema = {"type": "array", "minItems": 1, "maxItems": 2}
    assert validate([1], schema) == []
    assert validate([], schema) and validate([1, 2, 3], schema)


# --- manager -----------------------------------------------------------------------------------


def test_manager_uses_strata_for_text_only(strata):
    with FakeLlama(["vlm", "text-llm"]) as llama:
        m = SlotManager(_cfg(), {"llm-a": strata.url, "llm-b": llama.url}, poll=0)
        assert m.plan() == {"text_llm": ("llm-a", STRATA_MODEL), "vlm": ("llm-b", "vlm")}
        assert m.candidates("vlm") == ["llm-b"]
        assert all(r.ok for r in run_check(m))
        assert m.unload_all() == [("llm-a", STRATA_MODEL), ("llm-b", "vlm")]
        assert m.acquire("text_llm").model == STRATA_MODEL  # loads it again
        assert strata.loaded() == [STRATA_MODEL]


def test_text_falls_back_to_llamacpp_when_strata_is_down():
    with FakeLlama(["vlm", "text-llm"]) as llama:
        m = SlotManager(_cfg(), {"llm-a": "http://127.0.0.1:9", "llm-b": llama.url}, poll=0, timeout=0.5)
        lease = m.acquire("text_llm")
    assert (lease.slot, lease.model) == ("llm-b", "text-llm")


# --- compose -----------------------------------------------------------------------------------


def test_overlay_is_pinned_and_hardened():
    overlay = yaml.safe_load((ROOT / STRATA_TEXT_OVERLAY).read_text())
    assert list(overlay["services"]) == ["llm-a"]
    svc = overlay["services"]["llm-a"]
    assert svc["image"] == "ghcr.io/niko1221/strata:0.2.29-cuda12"
    assert svc["read_only"] is True and svc["cap_drop"] == ["ALL"] and "ports" not in svc and "networks" not in svc
    assert svc["security_opt"] == ["no-new-privileges:true"] and not svc["user"].startswith("0")
    assert svc["environment"]["ALLOW_DOWNLOAD"] == "0" and ":?" in svc["environment"]["API_KEY"]
    assert all(v.endswith(":ro") for v in svc["volumes"])


def test_volume_overlay_stays_read_only():
    text = (ROOT / "compose" / "strata-text-volume.yaml").read_text().replace("!override", "")
    mounts = yaml.safe_load(text)["services"]["llm-a"]["volumes"]
    assert all(m["read_only"] and m["type"] == "volume" for m in mounts)
