"""GPU broker: leases on the machine's GPUs, so nothing has to guess whether a GPU is free.

    from lss.gpu import lease

    with lease(vram_mb=4000, owner="tts", purpose="synthesis") as g:
        run_on(g.uuid)        # CUDA_VISIBLE_DEVICES for the child process

The broker URL comes from `LSS_GPU_BROKER_URL`. Server: `lss.gpu.server`; rules and API: docs/gpu-broker.md.
"""

from lss.gpu.client import BrokerClient, BrokerError, Lease, lease

__all__ = ["BrokerClient", "BrokerError", "Lease", "lease"]
