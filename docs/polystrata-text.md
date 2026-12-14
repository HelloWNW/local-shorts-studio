# Gemma 4 on PolyStrata as the text slot

The text slot (`llm-a`) can run [PolyStrata](https://github.com/simplexai-labs/PolyStrata), a Strata fork whose
`strata-poly` engine reads Gemma 4 26B-A4B from its GGUF file. This is the preferred text engine on a 12 GB
RTX 30 card with a second GPU for vision. **llama.cpp stays the fallback** and needs no extra image.

## Measured

The same 14 requests the pipeline sends, one RTX 3060, one run each:

| | Time | Generation | Valid JSON | Replies with foreign words |
|---|---|---|---|---|
| PolyStrata, Gemma 4 26B QAT + drafter | 76 s | 56 tok/s | 14/14 | 0 |
| llama.cpp, Gemma 4 26B (default flags) | 280 s | 15 tok/s | 14/14 | 0 |
| llama.cpp, Qwen4 35B | 254 s | 15 tok/s | 14/14 | 3 |

## Read this first

- **JSON is not enforced.** The server puts the schema in the prompt and checks the finished reply; a bad one is
  HTTP 502 `structured_output_failed`. `lss.slots` asks again at once, up to 3 times. About 1 reply in 28 needed it.
- **Text only.** Vision needs a second GPU on llama.cpp (`models.combined: false`).
- **The engine takes about 11 GB of VRAM.** It does not share its card.
- The image is built for one GPU architecture (`CUDA_ARCHITECTURES`, default 86 = RTX 30).

## Model files

From [unsloth/gemma-4-26B-A4B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF)
(Apache 2.0), about 15 GB, in a Docker volume:

```
<volume>/gemma4-26b-qat/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf
<volume>/gemma4-26b-qat/MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf
```

The default volume is `lss-polystrata-models` (`LSS_POLYSTRATA_VOLUME`), the default folder `gemma4-26b-qat`
(`LSS_POLYSTRATA_DIR`). Loading from a volume takes about 4 minutes.

## Switch to it

1. In `.env`: `LSS_STRATA_API_KEY` (`openssl rand -hex 24`), and add the overlay after the GPU overlays:

   ```
   COMPOSE_FILE=compose/compose.yaml:compose/gpu2.yaml:compose/polystrata-text.yaml
   ```

2. In `config.yaml`:

   ```yaml
   slots:
     text_backend: strata
     strata_model: gemma-4-26b-a4b
   ```

3. `docker compose build llm-a && docker compose up -d llm-a`, then recreate the services that read the key or the
   config (`orchestrator`, `gpu-broker`). Whatever calls `llm-a` through `lss.slots` needs `LSS_STRATA_API_KEY`.
4. With the GPU broker, register the loaded model so it can be unloaded for another job:

   ```bash
   lss gpu acquire --gpu <name> --vram 11000 --owner llm-a --purpose "text-llm resident" --ttl 0 --no-wait \
     --unload-url http://llm-a:8080/v1/unload --unload-body '{"model": "gemma-4-26b-a4b"}'
   ```

## Fall back to llama.cpp

Remove the overlay from `COMPOSE_FILE`, set `text_backend: llamacpp` (or drop `slots:`), recreate `llm-a`, and
register its lease with `--vram 10600 --unload-url http://llm-a:8080/models/unload --unload-body '{"model": "text-llm"}'`.
