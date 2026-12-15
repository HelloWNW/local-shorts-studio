# GPU broker

One service (`gpu-broker`) hands out VRAM leases on the machine's GPUs. **Nothing uses a GPU without a lease.**
`lss gpu status` answers "is a GPU free?"; container lists and notes go stale.

## Use it

```bash
export LSS_GPU_BROKER_URL=http://127.0.0.1:18098     # http://gpu-broker:8098 from a container
lss gpu status
lss gpu run --gpu any --vram 4000 --purpose "asr test" -- sh -c 'docker run -e CUDA_VISIBLE_DEVICES=$LSS_GPU_UUID ...'
```

`run` waits in the queue, sets `CUDA_VISIBLE_DEVICES` and `LSS_GPU_UUID` for the command, keeps the lease alive and
releases it when the command ends. If `lss gpu run` itself is killed, the lease expires after `--ttl` (60 s).
`docker run -d` returns at once and so releases at once: keep the container in the foreground.

`python -m lss.gpu ...` is the same set of commands with only the standard library (`PYTHONPATH=src`).

In Python:

```python
from lss.gpu import lease

with lease(vram_mb=2000, owner="tts", purpose="synthesis", gpu="any", timeout=600) as g:
    subprocess.run(cmd, env={**os.environ, **g.env()})
    # g.lost is set if the broker dropped the lease (restarted without its volume, or expiry)
```

## Rules of admission

- free = capacity − max(leased, used). Capacity is the card's VRAM minus `broker.reserve_mb`
  (or `broker.gpu_reserve_mb.<name>`, for a card that drives a display). `used` is from `nvidia-smi`, so memory taken
  without a lease is not handed out; more than `unknown_threshold_mb` of it is flagged as `UNKNOWN USAGE`.
- `gpu: "any"` tries `broker.any_order`, else the config order.
- The queue is by priority, then age. A request that cannot be granted blocks its GPUs for those behind it.
- A request that can never fit is refused (422) instead of queued.

## Resident models

A service that keeps a model loaded takes a lease with `unload_url` (and `ttl_sec: 0` to stay until evicted). When
a request does not fit, the broker calls the URL of the least recently used idle resident and drops its lease. It
only does so if evicting idle residents would make the request fit.

```bash
lss gpu acquire --gpu gpu1 --vram 11000 --purpose qwen4 --owner llm-a --ttl 0 \
  --unload-url http://llm-a:8080/models/unload --unload-body '{"model": "<model id>"}'
```

- A model that is **already loaded** is registered with `--adopt` (`"adopt": true`): its memory is in use, so it is
  only checked against other leases.
- When the broker starts, it drops stored residents whose memory is not in use (after a machine restart nothing is
  loaded), busy ones included. Register them again once they have loaded.
- `lss gpu busy <id>` / `busy <id> --off` sets and clears the busy flag by hand.
- The unload URL must be on a host in `broker.unload_hosts` (default: the LLM slots, `tts` and `asr`).
- A Strata-family text slot ([polystrata-text.md](polystrata-text.md)) unloads at `/v1/unload` and needs its API key: give the broker `LSS_STRATA_API_KEY`, which it sends to `llm-a` only.
- Heartbeat with `{"busy": true}` while serving so the model is not unloaded under a request, and
  `{"busy": false}` afterwards (this also marks it recently used).
- **Take the lease again before loading again.** llama.cpp's router reloads a model on the next request by itself;
  such a load holds no lease and shows up as unknown usage.

## API

| Call | Body | Answer |
|---|---|---|
| `POST /leases` | `gpu` (name, UUID, `any`), `vram_mb`, `owner`, `purpose`, `ttl_sec` (120), `priority` (0), `wait` (false), `unload_url`, `unload_body`, `busy` (false; a resident only: not evicted until it clears the mark) | 201 lease, or 202 queued with `position`; 409 not now (`wait` false); 422 never fits |
| `GET /leases/<id>` | | the lease; keeps a queued request alive; 404 when gone |
| `POST /leases/<id>/heartbeat` | `busy`, `used` (optional) | renews for another `ttl_sec` |
| `DELETE /leases/<id>` | | released |
| `GET /status` | | per GPU: leases, capacity, leased, used, free, unknown; the queue |
| `GET /health` | | 200 once `nvidia-smi` was read |

A queued request must be polled within its `ttl_sec` or it leaves the queue.

## Deploy

`config.yaml` needs `gpus` (and optionally a `broker` block, see `config/config.example.yaml`).

```bash
docker compose build gpu-broker
docker compose up -d --no-deps gpu-broker gpu-broker-port
```

The broker is on `lss-internal` only: no route out, `utility` driver capability (no compute), read-only root,
state in the `lss-broker` volume. `gpu-broker-port` is a TCP forwarder that publishes it on `127.0.0.1:18098`.

## Limits

- Leases are cooperative: the broker cannot stop a process that ignores it, only show it (`UNKNOWN USAGE`).
- No authentication. Anything on `lss-internal` or the host can release any lease.
- On Windows + WSL2, `nvidia-smi` in a container reports memory used by Windows programs too, but not their names.
