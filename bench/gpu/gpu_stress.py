"""Stability test for one GPU (selected via CUDA_VISIBLE_DEVICES).

Phases: device query -> PCIe bandwidth -> VRAM pattern test -> SGEMM burn with
result-consistency check. Exits non-zero on any mismatch or CUDA error.
"""
import os
import sys
import time

import cupy as cp

BURN_SEC = int(os.environ.get("BURN_SEC", "600"))
MEM_PASSES = int(os.environ.get("MEM_PASSES", "3"))
MEM_FRACTION = float(os.environ.get("MEM_FRACTION", "0.85"))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def device_query():
    n = cp.cuda.runtime.getDeviceCount()
    props = cp.cuda.runtime.getDeviceProperties(0)
    free, total = cp.cuda.runtime.memGetInfo()
    log(f"visible devices={n} name={props['name'].decode()} "
        f"cc={props['major']}.{props['minor']} total={total >> 20}MiB free={free >> 20}MiB "
        f"pciBus={props['pciBusID']:02x}")
    return n


def pcie_bandwidth():
    size = 256 << 20
    host = cp.cuda.alloc_pinned_memory(size)
    dev = cp.cuda.alloc(size)
    for direction in ("H2D", "D2H"):
        cp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        for _ in range(8):
            if direction == "H2D":
                dev.copy_from_host(host.ptr, size)
            else:
                dev.copy_to_host(host.ptr, size)
        cp.cuda.Device().synchronize()
        gbps = 8 * size / (time.perf_counter() - t0) / 1e9
        log(f"PCIe {direction}: {gbps:.2f} GB/s")


def vram_test():
    free, _ = cp.cuda.runtime.memGetInfo()
    chunk_bytes = 256 << 20
    chunk_elems = chunk_bytes // 4  # uint32
    n_chunks = int(free * MEM_FRACTION) // chunk_bytes
    log(f"VRAM test: {n_chunks} x 256MiB chunks ({n_chunks * 256} MiB), {MEM_PASSES} passes")
    chunks = [cp.empty(chunk_elems, dtype=cp.uint32) for _ in range(n_chunks)]
    idx = cp.arange(chunk_elems, dtype=cp.uint32)
    errors = 0
    for p in range(MEM_PASSES):
        for pat in (0x00000000, 0xFFFFFFFF, 0xAAAAAAAA, 0x55555555):
            keys = [cp.uint32(pat ^ ((i * 2654435761) & 0xFFFFFFFF)) for i in range(n_chunks)]
            for c, k in zip(chunks, keys):
                cp.bitwise_xor(idx, k, out=c)
            cp.cuda.Device().synchronize()
            for i, (c, k) in enumerate(zip(chunks, keys)):
                bad = int(cp.count_nonzero(c != (idx ^ k)))
                if bad:
                    errors += bad
                    log(f"  MISMATCH pass={p} pattern={pat:#010x} chunk={i} bad_words={bad}")
        log(f"  pass {p + 1}/{MEM_PASSES} done, cumulative errors={errors}")
    del chunks
    cp.get_default_memory_pool().free_all_blocks()
    return errors


def sgemm_burn():
    n = 8192
    rs = cp.random.RandomState(1234)
    a = rs.standard_normal((n, n), dtype=cp.float32)
    b = rs.standard_normal((n, n), dtype=cp.float32)
    ref = a @ b
    flop = 2 * n ** 3
    log(f"SGEMM burn {BURN_SEC}s, n={n}")
    t_start = last_report = time.perf_counter()
    iters = mismatches = 0
    while time.perf_counter() - t_start < BURN_SEC:
        c = a @ b
        if iters % 10 == 0 and not bool(cp.array_equal(c, ref)):
            mismatches += 1
            log(f"  RESULT MISMATCH iter={iters} differing_elems={int(cp.count_nonzero(c != ref))}")
        iters += 1
        now = time.perf_counter()
        if now - last_report >= 30:
            cp.cuda.Device().synchronize()
            tflops = iters * flop / (now - t_start) / 1e12
            log(f"  t={now - t_start:5.0f}s iters={iters} avg={tflops:.2f} TFLOPS mismatches={mismatches}")
            last_report = now
    cp.cuda.Device().synchronize()
    log(f"SGEMM done iters={iters} mismatches={mismatches}")
    return mismatches


def main():
    n = device_query()
    if n != 1:
        log(f"WARNING: expected exactly 1 visible device, got {n} (UUID pinning not honored?)")
    pcie_bandwidth()
    mem_err = vram_test()
    burn_err = sgemm_burn()
    ok = mem_err == 0 and burn_err == 0
    log(f"RESULT: {'PASS' if ok else 'FAIL'} vram_errors={mem_err} sgemm_mismatches={burn_err}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    try:
        main()
    except cp.cuda.runtime.CUDARuntimeError as e:
        log(f"RESULT: FAIL CUDA error: {e}")
        sys.exit(2)
