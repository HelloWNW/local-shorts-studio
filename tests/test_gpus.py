from lss.gpus import DetectedGpu, parse_nvidia_smi_csv

CSV = """\
0, NVIDIA GeForce RTX 3060, GPU-00000000-0000-0000-0000-0000000000a0, 12288
1, NVIDIA GeForce GTX 1080 Ti, GPU-00000000-0000-0000-0000-0000000000a1, 11264
"""


def test_parse_two_gpus():
    gpus = parse_nvidia_smi_csv(CSV)
    assert gpus == [
        DetectedGpu(0, "GPU-00000000-0000-0000-0000-0000000000a0", "NVIDIA GeForce RTX 3060", 12288),
        DetectedGpu(1, "GPU-00000000-0000-0000-0000-0000000000a1", "NVIDIA GeForce GTX 1080 Ti", 11264),
    ]


def test_parse_ignores_blank_and_malformed_lines():
    text = "\n  \nnot,a,gpu\n" + CSV.splitlines()[0] + "\n"
    gpus = parse_nvidia_smi_csv(text)
    assert [g.index for g in gpus] == [0]


def test_parse_handles_mib_suffix():
    gpus = parse_nvidia_smi_csv("0, Some GPU, GPU-00000000-0000-0000-0000-0000000000a0, 8192 MiB\n")
    assert gpus[0].memory_mb == 8192
