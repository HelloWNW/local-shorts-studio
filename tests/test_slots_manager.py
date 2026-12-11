import pytest

from lss.config import Config
from lss.slots.client import SlotError
from lss.slots.manager import SlotManager, model_id
from slots_fake import FakeLlama

U = "GPU-00000000-0000-0000-0000-00000000000{}"


def cfg(n=1, *, combined=False, placement=None):
    gpus = {f"gpu{i}": {"uuid": U.format(i), "slot": f"llm-{'abc'[i]}"} for i in range(n)}
    names = list(gpus)
    models = {"text_llm": {"file": "text-llm/model.gguf"}, "asr": "large-v3-turbo"}
    if combined:
        models["text_llm"]["mmproj"] = "text-llm/mmproj.gguf"
        models["combined"] = True
    else:
        models["vlm"] = {"file": "vlm/model.gguf", "mmproj": "vlm/mmproj.gguf"}
    placement = placement or {
        "text_llm": names,
        "vlm": names[1:] + names[:1],
        "asr": names[2:] + names[:2] + ["cpu"],
    }
    return Config.model_validate({"gpus": gpus, "placement": placement, "models": models})


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_model_id():
    assert model_id("vlm/model.gguf") == "vlm"
    assert model_id("Qwen3-8B-Q4_K_M.gguf") == "Qwen3-8B-Q4_K_M"
    assert model_id("a/b/c.gguf") == "b"


def test_single_gpu_both_tasks_on_slot_a():
    with FakeLlama(["text-llm", "vlm"]) as f:
        m = SlotManager(cfg(1), {"llm-a": f.url}, poll=0)
        assert m.plan() == {"text_llm": ("llm-a", "text-llm"), "vlm": ("llm-a", "vlm")}


def test_single_gpu_swap_keeps_one_model_resident():
    with FakeLlama(["text-llm", "vlm"]) as f:
        m = SlotManager(cfg(1), {"llm-a": f.url}, poll=0)
        lease = m.acquire("text_llm")
        assert (lease.slot, lease.model) == ("llm-a", "text-llm")
        assert f.loaded() == ["text-llm"]
        lease = m.acquire("vlm")
        assert f.loaded() == ["vlm"]
        unload = f.calls("/models/unload")
        assert [b["model"] for b in unload] == ["text-llm"]
        # unload happened before the load of the new model
        paths = [p for _, p, _ in f.requests if p in ("/models/load", "/models/unload")]
        assert paths == ["/models/load", "/models/unload", "/models/load"]


def test_acquire_same_model_twice_does_not_reload():
    with FakeLlama(["text-llm", "vlm"]) as f:
        m = SlotManager(cfg(1), {"llm-a": f.url}, poll=0)
        m.acquire("text_llm")
        m.acquire("text_llm")
        assert len(f.calls("/models/load")) == 1


def test_combined_mode_vlm_uses_text_model_no_swap():
    with FakeLlama(["text-llm"]) as f:
        m = SlotManager(cfg(1, combined=True), {"llm-a": f.url}, poll=0)
        assert m.model_for("vlm") == "text-llm"
        m.acquire("text_llm")
        lease = m.acquire("vlm")
        assert lease.model == "text-llm"
        assert f.calls("/models/unload") == []
        assert len(f.calls("/models/load")) == 1


def test_multi_gpu_tasks_on_own_slots():
    with FakeLlama(["text-llm", "vlm"]) as a, FakeLlama(["text-llm", "vlm"]) as b:
        m = SlotManager(cfg(3), {"llm-a": a.url, "llm-b": b.url, "llm-c": "http://127.0.0.1:9"}, poll=0)
        assert m.acquire("text_llm").slot == "llm-a"
        assert m.acquire("vlm").slot == "llm-b"
        assert a.loaded() == ["text-llm"] and b.loaded() == ["vlm"]
        assert a.calls("/models/unload") == [] and b.calls("/models/unload") == []


def test_skip_moves_down_priority_list():
    with FakeLlama(["text-llm", "vlm"]) as a, FakeLlama(["text-llm", "vlm"]) as b:
        m = SlotManager(cfg(2), {"llm-a": a.url, "llm-b": b.url}, poll=0)
        assert m.slot_for("text_llm") == "llm-a"
        assert m.slot_for("text_llm", skip={"gpu0"}) == "llm-b"
        lease = m.acquire("text_llm", skip={"gpu0"})
        assert lease.slot == "llm-b" and b.loaded() == ["text-llm"]


def test_unhealthy_slot_falls_through():
    with FakeLlama(["text-llm", "vlm"]) as a, FakeLlama(["text-llm", "vlm"]) as b:
        a.health_status = 503
        m = SlotManager(cfg(2), {"llm-a": a.url, "llm-b": b.url}, poll=0)
        assert m.acquire("text_llm").slot == "llm-b"


def test_no_slot_available_raises():
    with FakeLlama(["text-llm", "vlm"]) as a:
        a.health_status = 503
        m = SlotManager(cfg(1), {"llm-a": a.url}, poll=0)
        with pytest.raises(SlotError, match="no healthy slot"):
            m.acquire("text_llm")
        with pytest.raises(SlotError, match="no slot"):
            m.slot_for("text_llm", skip={"gpu0"})


def test_failed_load_tries_next_slot():
    with FakeLlama(["text-llm", "vlm"]) as a, FakeLlama(["text-llm", "vlm"]) as b:
        a.fail_load.add("text-llm")
        m = SlotManager(cfg(2), {"llm-a": a.url, "llm-b": b.url}, poll=0)
        assert m.acquire("text_llm").slot == "llm-b"


def test_slot_without_url_is_skipped():
    with FakeLlama(["text-llm", "vlm"]) as b:
        m = SlotManager(cfg(2), {"llm-b": b.url}, poll=0)
        assert m.acquire("text_llm").slot == "llm-b"


def test_asr_is_not_an_llm_task():
    m = SlotManager(cfg(1), {"llm-a": "http://x"}, poll=0)
    with pytest.raises(ValueError):
        m.slot_for("asr")


def test_idle_models_unload_after_keep_alive():
    clock = Clock()
    with FakeLlama(["text-llm", "vlm"]) as f:
        m = SlotManager(cfg(1), {"llm-a": f.url}, poll=0, keep_alive_s=120, clock=clock)
        m.acquire("text_llm")
        clock.t = 60
        assert m.release_idle() == []
        assert f.loaded() == ["text-llm"]
        m.acquire("text_llm")  # touch refreshes the timer
        clock.t = 179
        assert m.release_idle() == []
        clock.t = 181
        assert m.release_idle() == [("llm-a", "text-llm")]
        assert f.loaded() == []


def test_dedicated_slot_keeps_model_resident():
    clock = Clock()
    with FakeLlama(["text-llm", "vlm"]) as a, FakeLlama(["text-llm", "vlm"]) as b:
        m = SlotManager(cfg(3), {"llm-a": a.url, "llm-b": b.url}, poll=0, keep_alive_s=120, clock=clock)
        assert m.dedicated("llm-a") and m.dedicated("llm-b") and not m.dedicated("llm-c")
        m.acquire("text_llm")
        clock.t = 10_000
        assert m.release_idle() == []
        assert a.loaded() == ["text-llm"]


def test_single_gpu_combined_is_not_dedicated():
    # asr also leads on gpu0, so the GPU is shared and the model unloads when idle
    m = SlotManager(cfg(1, combined=True), {"llm-a": "http://x"}, poll=0)
    assert not m.dedicated("llm-a")


def test_keep_alive_none_means_forever():
    clock = Clock()
    with FakeLlama(["text-llm", "vlm"]) as f:
        m = SlotManager(cfg(1), {"llm-a": f.url}, poll=0, keep_alive_s=None, clock=clock)
        m.acquire("text_llm")
        clock.t = 1e9
        assert m.release_idle() == []


def test_unload_all():
    with FakeLlama(["text-llm", "vlm"]) as f:
        m = SlotManager(cfg(1), {"llm-a": f.url}, poll=0)
        m.acquire("vlm")
        assert m.unload_all() == [("llm-a", "vlm")]
        assert f.loaded() == []


def test_lease_chat_uses_model():
    with FakeLlama(["text-llm", "vlm"]) as f:
        m = SlotManager(cfg(1), {"llm-a": f.url}, poll=0)
        lease = m.acquire("text_llm")
        r = lease.chat([{"role": "user", "content": "hi"}])
        assert r.content == "hello"
        assert f.calls("/v1/chat/completions")[-1]["model"] == "text-llm"
