"""The PolyStrata text slot: the launcher in services/polystrata and compose/polystrata-text.yaml."""

import importlib.util
import urllib.request
from pathlib import Path

import pytest
import yaml

from lss.config import load_config
from lss.gpu.broker import post_unload
from lss.slots.strata import API_KEY_ENV

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("polystrata_entrypoint", ROOT / "services/polystrata/entrypoint.py")
entrypoint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entrypoint)

GPUS = [("0", "GPU-aaaa"), ("1", "GPU-bbbb")]


class _UniqueKeys(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    keys = [loader.construct_object(k, deep=deep) for k, _ in node.value]
    assert len(keys) == len(set(keys)), f"duplicate key in {keys}"
    return yaml.SafeLoader.construct_mapping(loader, node, deep)


_UniqueKeys.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)
_UniqueKeys.add_constructor("!override", lambda loader, node: loader.construct_sequence(node, deep=True))


@pytest.mark.parametrize("name", ["polystrata-text.yaml", "strata-text.yaml", "compose.yaml"])
def test_compose_files_have_no_duplicate_keys(name):
    assert yaml.load((ROOT / "compose" / name).read_text(encoding="utf-8"), Loader=_UniqueKeys)["services"]


def test_overlay_is_locked_down():
    doc = yaml.load((ROOT / "compose/polystrata-text.yaml").read_text(encoding="utf-8"), Loader=_UniqueKeys)
    llm = doc["services"]["llm-a"]
    assert llm["user"] == "10001:10001" and llm["read_only"] is True
    assert llm["cap_drop"] == ["ALL"] and llm["security_opt"] == ["no-new-privileges:true"]
    assert llm["volumes"][0]["read_only"] is True
    assert llm["shm_size"] == "2g" and llm["ulimits"]["memlock"] == -1
    assert "ports" not in llm
    assert llm["environment"]["STRATA_API_KEY"].startswith("${LSS_STRATA_API_KEY:?")


def test_three_gpu_example_uses_the_served_model_name():
    cfg = load_config(ROOT / "config/examples/three-gpu.yaml")
    doc = yaml.load((ROOT / "compose/polystrata-text.yaml").read_text(encoding="utf-8"), Loader=_UniqueKeys)
    assert cfg.slots.text_backend == "strata"
    assert cfg.slots.strata_model == doc["services"]["llm-a"]["environment"]["POLY_MODEL_NAME"]


def test_gpu_index_is_looked_up_from_the_uuid():
    assert entrypoint.gpu_index("GPU-BBBB", lambda: GPUS) == 1
    assert entrypoint.gpu_index("0", lambda: pytest.fail("not asked")) == 0
    assert entrypoint.gpu_index("", lambda: GPUS[1:]) == 1
    for wanted in ("GPU-cccc", ""):
        with pytest.raises(SystemExit):
            entrypoint.gpu_index(wanted, lambda: GPUS)


def test_run_config():
    env = {"POLY_MODEL": "m.gguf", "POLY_DRAFT_MODEL": "MTP/d.gguf", "POLY_MODEL_NAME": "gemma"}
    cfg = entrypoint.run_config(env, 1)
    assert cfg["gpu"] == 1 and cfg["model_name"] == "gemma" and cfg["parallel"] == 1
    args = cfg["args"]
    assert args[args.index("--model") + 1] == "/models/m.gguf"
    assert args[args.index("--draft-model") + 1] == "/models/MTP/d.gguf"
    assert args[args.index("--threads") + 1] == "4" and "--no-draft" not in args
    assert "--no-draft" in entrypoint.run_config({**env, "POLY_DRAFT_MODEL": ""}, 0)["args"]
    assert entrypoint.missing_files(cfg) == ["/models/m.gguf", "/models/MTP/d.gguf"]


@pytest.mark.parametrize(
    ("url", "sent"), [("http://llm-a:8080/v1/unload", "Bearer k"), ("http://tts:8093/unload", None)]
)
def test_broker_sends_the_key_only_to_the_text_slot(monkeypatch, url, sent):
    seen = {}

    class _Reply:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake(request, timeout):
        seen["auth"] = request.get_header("Authorization")
        return _Reply()

    monkeypatch.setenv(API_KEY_ENV, "k")
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    assert post_unload(url, {}) == "ok"
    assert seen["auth"] == sent
