from pathlib import Path

import pytest
from pydantic import ValidationError

from lss.config import Config, default_config_for, load_config
from lss.gpus import DetectedGpu

ROOT = Path(__file__).resolve().parents[1]


def gpu(i, mem):
    return DetectedGpu(i, f"GPU-00000000-0000-0000-0000-00000000000{i}", f"gpu{i}", mem)


def single():
    return {
        "gpus": {"gpu0": {"uuid": "GPU-00000000-0000-0000-0000-000000000000", "slot": "llm-a"}},
        "placement": {"text_llm": ["gpu0"], "vlm": ["gpu0"], "asr": ["gpu0", "cpu"]},
        "models": {
            "text_llm": {"file": "text.gguf"},
            "vlm": {"file": "vl.gguf", "mmproj": "mmproj.gguf"},
            "asr": "large-v3-turbo",
        },
    }


def test_single_gpu_profile():
    cfg = Config.model_validate(single())
    assert cfg.profile == "single"
    assert cfg.translate.backend == "local_llm"


def test_unknown_gpu_in_placement_rejected():
    data = single()
    data["placement"]["vlm"] = ["gpu9"]
    with pytest.raises(ValidationError, match="unknown GPU 'gpu9'"):
        Config.model_validate(data)


@pytest.mark.parametrize("task", ["text_llm", "vlm"])
def test_cpu_only_allowed_for_asr(task):
    data = single()
    data["placement"][task] = ["gpu0", "cpu"]
    with pytest.raises(ValidationError, match="cpu"):
        Config.model_validate(data)


def test_empty_placement_rejected():
    data = single()
    data["placement"]["text_llm"] = []
    with pytest.raises(ValidationError):
        Config.model_validate(data)


def test_duplicate_uuid_rejected():
    data = single()
    data["gpus"]["gpu1"] = {"uuid": data["gpus"]["gpu0"]["uuid"], "slot": "llm-b"}
    with pytest.raises(ValidationError, match="duplicate GPU uuid"):
        Config.model_validate(data)


def test_combined_requires_mmproj_on_text_model():
    data = single()
    data["models"] = {"text_llm": {"file": "text.gguf"}, "asr": "large-v3-turbo", "combined": True}
    with pytest.raises(ValidationError, match="mmproj"):
        Config.model_validate(data)
    data["models"]["text_llm"]["mmproj"] = "mmproj.gguf"
    assert Config.model_validate(data).models.combined


def test_vlm_model_required_unless_combined():
    data = single()
    del data["models"]["vlm"]
    with pytest.raises(ValidationError, match="vlm"):
        Config.model_validate(data)


def test_default_config_one_gpu_is_sequential():
    cfg = Config.model_validate(default_config_for([gpu(0, 8192)]))
    assert cfg.profile == "single"
    assert cfg.placement.text_llm == ["gpu0"]
    assert cfg.placement.vlm == ["gpu0"]
    assert cfg.placement.asr == ["gpu0", "cpu"]


def test_default_config_two_gpus_splits_text_and_vision():
    cfg = Config.model_validate(default_config_for([gpu(0, 8192), gpu(1, 12288)]))
    assert cfg.profile == "multi"
    assert cfg.placement.text_llm[0] == "gpu1"  # largest VRAM gets the text LLM
    assert cfg.placement.vlm[0] == "gpu0"
    assert cfg.placement.asr == ["gpu0", "gpu1", "cpu"]


def test_default_config_three_gpus_one_task_each():
    cfg = Config.model_validate(default_config_for([gpu(0, 12288), gpu(1, 11264), gpu(2, 11264)]))
    firsts = {cfg.placement.text_llm[0], cfg.placement.vlm[0], cfg.placement.asr[0]}
    assert firsts == {"gpu0", "gpu1", "gpu2"}
    assert cfg.placement.text_llm[0] == "gpu0"
    assert cfg.placement.asr[-1] == "cpu"
    assert [g.slot for g in cfg.gpus.values()] == ["llm-a", "llm-b", "llm-c"]


def test_default_config_requires_a_gpu():
    with pytest.raises(ValueError, match="at least one GPU"):
        default_config_for([])


@pytest.mark.parametrize("path", ["config/config.example.yaml", "config/examples/three-gpu.yaml"])
def test_shipped_examples_validate(path):
    cfg = load_config(ROOT / path)
    assert cfg.gpus
