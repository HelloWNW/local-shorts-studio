"""Encoder choice: NVENC on a lease, libx264 only when CPU fallback is allowed."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from lss.config import Config
from lss.gpu import BrokerError
from lss.render import encoder as enc

UUID = "GPU-00000000-0000-0000-0000-000000000000"


def config(**render):
    return Config.model_validate(
        {
            "gpus": {
                "gpu1": {"uuid": UUID, "slot": "llm-a"},
                "gpu2": {"uuid": UUID[:-1] + "1", "slot": "llm-b"},
            },
            "placement": {"text_llm": ["gpu1"], "vlm": ["gpu2", "gpu1"], "asr": ["gpu1"]},
            "models": {"text_llm": {"file": "t.gguf"}, "vlm": {"file": "v.gguf", "mmproj": "m.gguf"}},
            "render": render,
        }
    )


def fake_lease(monkeypatch, errors=()):
    """`errors[i]` is raised by the i-th request; after that leases are granted."""
    asked, released = [], []

    @contextmanager
    def lease(**kw):
        asked.append(kw)
        if len(asked) <= len(errors) and errors[len(asked) - 1]:
            raise errors[len(asked) - 1]
        try:
            yield SimpleNamespace(gpu=kw["gpu"], env=lambda: {"CUDA_VISIBLE_DEVICES": UUID})
        finally:
            released.append(kw["gpu"])

    monkeypatch.setattr(enc, "lease", lease)
    monkeypatch.delenv("LSS_RENDER_ALLOW_CPU_FALLBACK", raising=False)
    return asked, released


BUSY = BrokerError("no room", 409)


def test_placement_defaults_to_the_vision_cards():
    assert config().placement.render == ["gpu2", "gpu1"]


def test_nvenc_on_the_leased_card(monkeypatch):
    asked, released = fake_lease(monkeypatch)
    with enc.pick(config(vram_mb=350), []) as video:
        assert (video.name, video.gpu, released) == ("h264_nvenc", "gpu2", [])
        assert video.input_args == ("-hwaccel", "cuda") and video.env["CUDA_VISIBLE_DEVICES"] == UUID
    assert released == ["gpu2"]
    assert (asked[0]["vram_mb"], asked[0]["owner"], asked[0]["wait"]) == (350, "render", False)


def test_next_card_then_queue(monkeypatch):
    asked, _ = fake_lease(monkeypatch, [BUSY])
    with enc.pick(config(), []) as video:
        assert video.gpu == "gpu1"
    asked, _ = fake_lease(monkeypatch, [BUSY, BUSY])
    with enc.pick(config(), []) as video:
        assert video.gpu == "gpu2"
    assert [a["wait"] for a in asked] == [False, False, True]


def test_no_gpu_is_an_error_without_fallback(monkeypatch):
    fake_lease(monkeypatch, [BrokerError("no GPU broker")])
    with pytest.raises(enc.GpuUnavailable, match="no GPU broker"), enc.pick(config(), []):
        pass


def test_fallback_to_libx264(monkeypatch):
    fake_lease(monkeypatch, [BUSY, BUSY, BrokerError("still busy")])
    warnings = []
    with enc.pick(config(allow_cpu_fallback=True), warnings) as video:
        assert (video.name, video.gpu) == ("libx264", None)
    assert "still busy" in warnings[0]


def test_errors_inside_the_block_are_not_swallowed(monkeypatch):
    _, released = fake_lease(monkeypatch)
    with pytest.raises(RuntimeError, match="boom"), enc.pick(config(), []):
        raise RuntimeError("boom")
    assert released == ["gpu2"]


def test_env_switch(monkeypatch):
    monkeypatch.setenv("LSS_RENDER_ALLOW_CPU_FALLBACK", "1")
    assert enc.settings_from(None).allow_cpu_fallback
    monkeypatch.delenv("LSS_RENDER_ALLOW_CPU_FALLBACK")
    assert not enc.settings_from(None).allow_cpu_fallback
