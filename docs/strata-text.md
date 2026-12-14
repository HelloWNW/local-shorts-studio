# Strata as the text slot (optional)

The preferred text engine is now PolyStrata with Gemma 4 ([polystrata-text.md](polystrata-text.md)), which uses the same client. This page is the older Qwen4 overlay.

[Strata](https://github.com/Niko1221/Strata) can run the `text_llm` task instead of llama.cpp. It was about 4x faster in the benchmark ([benchmarks.md](benchmarks.md)). **llama.cpp stays the default, and is the right choice for Japanese output.**

## Read this first

- **Japanese is poor with the pack used here (Qwen4-35B-A3B Compact).** Narration and commentary often mix in Chinese or English words. llama.cpp with the Q4_K_M model writes fluent Japanese for the same prompt. Asking without a JSON schema helps but does not fix it. English output looked fine. The benchmark's checks only measure length and format, so they do not catch this.
- **It needs about 23 GiB of RAM**, more than llama.cpp serving the same model family (13–20 GiB).
- **Text only.** Vision needs a second GPU on llama.cpp.
- **JSON is not enforced.** Strata asks for JSON in the prompt and has no grammar. `lss.slots` checks each reply against the schema and asks again, up to 3 times.

## What was checked

The overlay ran read-only, as a non-root user, with no capabilities, on a GTX 1080 Ti (not the 3060, which was in use):

| Check | Result |
|---|---|
| `lss slots check` JSON test, 5 runs | pass |
| Highlight and narration tasks, 5 runs each | all pass the benchmark checks, no retries |
| Commentary script with a nested schema, 3 Japanese + 3 English | valid JSON, no retries; Japanese quality poor |
| 11,700-token prompt (context 16,384) | pass |
| Reply cut off by `max_tokens` | error `HTTP 502 ... incomplete`, not retried |
| Unload through the slot manager | pass |

Speed and load time on the 3060 come from the benchmark runs, not from this overlay: load 186–413 s, highlight 9–10 s, narration under 2 s, with the files read from a Docker volume. Reload after an unload was not measured.

## Switch to Strata

1. Needs two or more GPUs, and the image `ghcr.io/niko1221/strata:0.2.29-cuda12` (`docker pull` it once).
2. Put the pack in place (below).
3. In `.env`, set `LSS_STRATA_API_KEY` (`openssl rand -hex 24`) and add the overlay to `COMPOSE_FILE`, after the GPU overlays:

   ```
   COMPOSE_FILE=compose/compose.yaml:compose/gpu2.yaml:compose/strata-text.yaml
   ```

   Also set `LSS_STRATA_GPU` to the number `nvidia-smi` gives the llm-a card if it is not 0: Strata cannot read a GPU UUID.

4. In `config.yaml`:

   ```yaml
   slots:
     text_backend: strata
   ```

5. `docker compose up -d llm-a`. The service name stays `llm-a`, so nothing else changes. Whatever calls `llm-a` through `lss.slots` needs `LSS_STRATA_API_KEY` in its environment.

To switch back, remove the overlay from `COMPOSE_FILE`, set `text_backend: llamacpp` and recreate `llm-a`.

## The pack files

Strata downloads them on a normal first start (`FAMILY=qwen4-35b-a3b`, `MODEL=Compact`, about 34 GB). The overlay itself never downloads.

**From the models folder (default).** `<models>/qwen4-35b-strata/` holds the `.strata` files, the `PLE-Q8_0.gguf` table and their `.done` files, and `pack/` holds `tokenizer/` and `tokenizer-hf/`.

**From a Docker volume.** Add `compose/strata-text-volume.yaml` after `strata-text.yaml` and set `LSS_STRATA_VOLUME` to a volume that Strata itself filled. Use this when the models folder is a slow mount, such as a folder shared into a Docker VM. There the load can exceed Strata's 10-minute limit and fail with `The model did not finish loading in time`.
