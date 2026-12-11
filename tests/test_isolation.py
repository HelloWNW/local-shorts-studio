from lss.gpus import check_container_isolation

UUID = "GPU-00000000-0000-0000-0000-0000000000a1"
ONE = "Available devices:\n  CUDA0: NVIDIA GeForce GTX 1080 Ti (11263 MiB, 10201 MiB free)\n"


def fake_runner(output, rc=0):
    calls = []

    def run(cmd):
        calls.append(cmd)
        return rc, output

    return run, calls


def test_isolation_ok_when_one_device_with_expected_name():
    run, calls = fake_runner(ONE)
    ok, detail = check_container_isolation(UUID, "NVIDIA GeForce GTX 1080 Ti", "img:tag", runner=run)
    assert ok, detail
    cmd = calls[0]
    assert f"CUDA_VISIBLE_DEVICES={UUID}" in cmd and "img:tag" in cmd and "--list-devices" in cmd


def test_isolation_fails_when_other_gpus_leak():
    run, _ = fake_runner(ONE + "  CUDA1: NVIDIA GeForce RTX 3060 (12287 MiB, 11000 MiB free)\n")
    ok, detail = check_container_isolation(UUID, "NVIDIA GeForce GTX 1080 Ti", "img:tag", runner=run)
    assert not ok and "2 CUDA devices" in detail


def test_isolation_fails_on_wrong_gpu():
    run, _ = fake_runner(ONE)
    ok, detail = check_container_isolation(UUID, "NVIDIA GeForce RTX 3060", "img:tag", runner=run)
    assert not ok and "expected" in detail


def test_isolation_fails_on_docker_error():
    run, _ = fake_runner("docker: Error response from daemon", rc=125)
    ok, detail = check_container_isolation(UUID, "x", "img:tag", runner=run)
    assert not ok and "exit 125" in detail
