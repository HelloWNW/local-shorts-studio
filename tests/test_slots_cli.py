import json
from pathlib import Path

import yaml

from lss.cli import main
from lss.slots.check import DEMO_SCHEMA, make_test_png, run_check, validate
from lss.slots.compose import compose_file_for
from lss.slots.manager import SlotManager
from slots_fake import FakeLlama

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "config.example.yaml"
CSV1 = "0, NVIDIA GeForce RTX 3060, GPU-00000000-0000-0000-0000-0000000000a0, 12288\n"
CSV3 = (
    CSV1
    + "1, NVIDIA GeForce GTX 1080 Ti, GPU-00000000-0000-0000-0000-0000000000a1, 11264\n"
    + "2, NVIDIA GeForce GTX 1080 Ti, GPU-00000000-0000-0000-0000-0000000000a2, 11264\n"
)


# --- schema validation and test image ---------------------------------------------------------


def test_validate_accepts_and_rejects():
    assert validate({"title": "x", "score": 1, "tags": []}, DEMO_SCHEMA) == []
    errs = validate({"title": 1, "tags": ["a", 2], "extra": True}, DEMO_SCHEMA)
    assert any("score" in e for e in errs)
    assert any("title" in e for e in errs)
    assert any("tags[1]" in e for e in errs)
    assert any("extra" in e for e in errs)
    assert validate(True, {"type": "integer"}) != []  # bool is not an integer


def test_make_test_png_is_png():
    data = make_test_png()
    assert data.startswith(b"\x89PNG\r\n\x1a\n") and b"IEND" in data


# --- run_check -------------------------------------------------------------------------------


def _single_cfg():
    from lss.config import load_config

    return load_config(CONFIG)


def test_run_check_single_gpu_passes_and_swaps():
    with FakeLlama(["text-llm", "vlm"]) as f:
        results = run_check(SlotManager(_single_cfg(), {"llm-a": f.url}, poll=0))
    assert [(r.task, r.ok) for r in results] == [("text_llm", True), ("vlm", True)]
    assert results[0].timings["predicted_per_second"] == 50.0
    assert [b["model"] for b in f.calls("/models/unload")] == ["text-llm"]


def test_run_check_flags_schema_violation():
    with FakeLlama(["text-llm", "vlm"]) as f:
        f.reply = lambda body: json.dumps({"title": "x"})
        results = run_check(SlotManager(_single_cfg(), {"llm-a": f.url}, poll=0))
    assert results[0].ok is False and "score" in results[0].detail


def test_run_check_flags_wrong_image_answer():
    with FakeLlama(["text-llm", "vlm"]) as f:
        f.reply = lambda body: "green" if "response_format" not in body else '{"title":"a","score":1,"tags":[]}'
        results = run_check(SlotManager(_single_cfg(), {"llm-a": f.url}, poll=0))
    assert results[1].ok is False and "red" in results[1].detail


def test_run_check_reports_unreachable_slot():
    results = run_check(SlotManager(_single_cfg(), {"llm-a": "http://127.0.0.1:9"}, poll=0, timeout=0.5))
    assert all(not r.ok for r in results)
    assert "no healthy slot" in results[0].detail


# --- CLI ---------------------------------------------------------------------------------------


def test_cli_slots_check_ok(capsys):
    with FakeLlama(["text-llm", "vlm"]) as f:
        rc = main(["slots", "check", "--config", str(CONFIG), "--url", f"llm-a={f.url}", "--unload"])
        assert f.loaded() == []
    out = capsys.readouterr().out
    assert rc == 0
    assert "text_llm" in out and "vlm" in out and "PASS" in out


def test_cli_slots_check_fail(capsys):
    with FakeLlama(["text-llm", "vlm"]) as f:
        f.reply = lambda body: "not json"
        rc = main(["slots", "check", "--config", str(CONFIG), "--url", f"llm-a={f.url}"])
    assert rc == 1
    assert "FAIL" in capsys.readouterr().out


def test_cli_slots_check_custom_image(tmp_path):
    img = tmp_path / "frame.jpg"
    img.write_bytes(b"\xff\xd8\xff fake jpeg")
    with FakeLlama(["text-llm", "vlm"]) as f:
        rc = main(["slots", "check", "--config", str(CONFIG), "--url", f"llm-a={f.url}", "--image", str(img)])
        url = f.calls("/v1/chat/completions")[-1]["messages"][0]["content"][1]["image_url"]["url"]
    assert rc == 0  # a custom image only needs a non-empty description
    assert url.startswith("data:image/jpeg;base64,")


def test_cli_slots_check_bad_url_arg(capsys):
    assert main(["slots", "check", "--config", str(CONFIG), "--url", "nonsense"]) == 2


def test_cli_slots_plan(capsys):
    assert main(["slots", "plan", "--config", str(CONFIG)]) == 0
    out = capsys.readouterr().out
    assert "text_llm" in out and "llm-a" in out and "http://127.0.0.1:18080" in out


# --- compose files and lss init ----------------------------------------------------------------


def test_compose_file_for():
    assert compose_file_for(1) == "compose/compose.yaml"
    assert compose_file_for(2) == "compose/compose.yaml:compose/gpu2.yaml"
    assert compose_file_for(3) == "compose/compose.yaml:compose/gpu2.yaml:compose/gpu3.yaml"
    assert compose_file_for(5) == compose_file_for(3)


def test_init_writes_compose_file_single(tmp_path):
    (tmp_path / "smi.csv").write_text(CSV1)
    assert main(["init", "--out-dir", str(tmp_path), "--nvidia-smi-csv", str(tmp_path / "smi.csv")]) == 0
    env = (tmp_path / ".env").read_text()
    assert "COMPOSE_FILE=compose/compose.yaml\n" in env
    assert "COMPOSE_PATH_SEPARATOR=:" in env


def test_init_writes_compose_file_three(tmp_path):
    (tmp_path / "smi.csv").write_text(CSV3)
    assert main(["init", "--out-dir", str(tmp_path), "--nvidia-smi-csv", str(tmp_path / "smi.csv")]) == 0
    env = (tmp_path / ".env").read_text()
    assert "COMPOSE_FILE=compose/compose.yaml:compose/gpu2.yaml:compose/gpu3.yaml\n" in env


def _load(name):
    return yaml.safe_load((ROOT / "compose" / name).read_text())


def test_compose_files_reference_existing_overlays():
    for part in compose_file_for(3).split(":"):
        assert (ROOT / part).is_file()


def test_compose_slot_services():
    common = _load("llm-common.yaml")["services"]["llm"]
    assert common["image"].endswith("ghcr.io/ggml-org/llama.cpp:full-cuda-v1.1.1}")
    for flag in ("--jinja", "--fit on", "--load-mode none", "--cache-ram 1024", "--models-dir /models"):
        assert flag in common["command"]
    assert common["networks"] == ["lss-internal"]
    assert any(v.endswith(":/models:ro") for v in common["volumes"])
    base = _load("compose.yaml")
    assert base["networks"]["lss-internal"]["internal"] is True
    for name, slot, letter in (
        ("compose.yaml", "llm-a", "A"),
        ("gpu2.yaml", "llm-b", "B"),
        ("gpu3.yaml", "llm-c", "C"),
    ):
        svc = _load(name)["services"][slot]
        assert f"GPU_SLOT_{letter}_UUID" in svc["environment"]["CUDA_VISIBLE_DEVICES"]
        dev = svc["deploy"]["resources"]["reservations"]["devices"][0]
        assert dev["device_ids"] == [f"${{GPU_SLOT_{letter}_UUID}}"]
        assert "ports" not in svc  # only the host-ports debug overlays publish ports
