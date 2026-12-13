from lss.cli import main
from lss.config import load_config

CSV = """\
0, NVIDIA GeForce RTX 3060, GPU-00000000-0000-0000-0000-0000000000a0, 12288
1, NVIDIA GeForce GTX 1080 Ti, GPU-00000000-0000-0000-0000-0000000000a1, 11264
2, NVIDIA GeForce GTX 1080 Ti, GPU-00000000-0000-0000-0000-0000000000a2, 11264
"""


def write_csv(tmp_path, text=CSV):
    p = tmp_path / "smi.csv"
    p.write_text(text)
    return p


def test_doctor_lists_gpus_and_profile(tmp_path, capsys):
    rc = main(["doctor", "--nvidia-smi-csv", str(write_csv(tmp_path))])
    out = capsys.readouterr().out
    assert rc == 0
    assert "3 GPU(s)" in out and "multi" in out


def test_doctor_fails_without_gpus(tmp_path, capsys):
    rc = main(["doctor", "--nvidia-smi-csv", str(write_csv(tmp_path, ""))])
    assert rc == 1
    assert "no NVIDIA GPU" in capsys.readouterr().err


def test_init_writes_valid_config_and_env(tmp_path):
    rc = main(["init", "--out-dir", str(tmp_path), "--nvidia-smi-csv", str(write_csv(tmp_path))])
    assert rc == 0
    cfg = load_config(tmp_path / "config.yaml")
    assert cfg.profile == "multi"
    env = (tmp_path / ".env").read_text()
    assert "GPU_SLOT_A_UUID=GPU-00000000-0000-0000-0000-0000000000a0" in env
    assert "GPU_SLOT_C_UUID=GPU-00000000-0000-0000-0000-0000000000a2" in env


def test_init_refuses_to_overwrite(tmp_path, capsys):
    csv = str(write_csv(tmp_path))
    assert main(["init", "--out-dir", str(tmp_path), "--nvidia-smi-csv", csv]) == 0
    assert main(["init", "--out-dir", str(tmp_path), "--nvidia-smi-csv", csv]) == 1
    assert "--force" in capsys.readouterr().err
    assert main(["init", "--out-dir", str(tmp_path), "--nvidia-smi-csv", csv, "--force"]) == 0


def test_config_validate(tmp_path, capsys):
    main(["init", "--out-dir", str(tmp_path), "--nvidia-smi-csv", str(write_csv(tmp_path))])
    assert main(["config", "validate", str(tmp_path / "config.yaml")]) == 0
    bad = tmp_path / "bad.yaml"
    bad.write_text("gpus: {}\n")
    assert main(["config", "validate", str(bad)]) == 1


def test_run_needs_a_url_or_a_job_folder(capsys):
    assert main(["run", "/no/such/folder"]) == 2


def test_init_caps_at_three_gpus(tmp_path):
    four = CSV + "3, NVIDIA Extra, GPU-00000000-0000-0000-0000-0000000000a3, 8192\n"
    assert main(["init", "--out-dir", str(tmp_path), "--nvidia-smi-csv", str(write_csv(tmp_path, four))]) == 0
    assert len(load_config(tmp_path / "config.yaml").gpus) == 3
