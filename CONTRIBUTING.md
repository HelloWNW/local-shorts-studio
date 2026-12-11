# Contributing to Local Shorts Studio

Thanks for your interest. This project is a design document plus benchmark tooling for a local-GPU video pipeline. Implementation has not started, so the most useful contributions right now are benchmark results, bug reports in `bench/`, and review of the design.

## Development Setup

```bash
git clone https://github.com/HelloWNW/local-shorts-studio.git
cd local-shorts-studio
./setup.sh
```

`setup.sh` checks for `python3`, `ffmpeg`, `curl`, and `ssh`. It regenerates the synthetic test transcript and downloads the test frames. It needs no sudo and installs nothing system-wide.

For the GPU and LLM benchmarks, see [bench/README.md](bench/README.md). That file covers host requirements, the paths the scripts expect, and what each metric means.

## Branches and Pull Requests

1. Fork the repository, or create a branch if you have write access. Use a short descriptive name, such as `bench/fix-transcript-check` or `docs/bench-metrics`.
2. Keep each PR to one topic. Describe what changed and why.
3. Run the checks below before you push.
4. If you add a benchmark result, include the GPU model, driver version, model file name and quantization, llama.cpp image tag, and the raw `results.jsonl` lines. Do not include hostnames, IP addresses, UUIDs, or account names.
5. Open the PR against `main`.

## Checks

There is no test suite, linter, or build step yet. These checks are what exists today:

```bash
bash -n setup.sh bench/gpu/run_stress.sh bench/llm/run_candidate.sh bench/llm/dl.sh bench/llm/fetch_frames.sh
python3 -m py_compile bench/llm/bench.py bench/llm/make_transcript.py bench/gpu/gpu_stress.py
```

`py_compile` writes `__pycache__/` directories, which `.gitignore` already excludes.

## Code Style

- **Shell:** start scripts with `#!/usr/bin/env bash` and `set -euo pipefail` (or `set -uo pipefail` when a failed command should not abort the script, as in `run_candidate.sh`). Quote variables. Print a clear error message before exiting on a missing prerequisite.
- **Python:** the `bench/llm` scripts use only the standard library. Keep it that way unless there is a strong reason. The GPU test needs CuPy and is the only exception.
- **Configuration:** read settings from environment variables. Do not hard-code hostnames, paths that only exist on one machine, or credentials. GPUs are pinned by UUID, never by index.
- **Generated data:** do not commit generated outputs such as `results.jsonl`, `bench/llm/logs/`, or the fetched frames. `.gitignore` already covers them.
- **Design document:** `README.md` is the design. Propose changes in an issue or PR with the reasoning. The implementation rules in its section 14 apply to all contributors.

## Hard Constraints

These come from the design (README section 1.2) and are not negotiable in contributions:

- All inference runs locally. Do not add calls to external LLM, vision, ASR, or TTS APIs.
- Use only sources you have rights to. Do not add tooling that bypasses platform terms.

## Reporting Issues

Use the templates in [`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE/). For bugs, include the exact command, the output, and your environment. Redact hostnames, IP addresses, GPU UUIDs, and tokens before posting.

## Using Claude Code

This repository includes a [`CLAUDE.md`](CLAUDE.md) that gives Claude Code the commands, architecture, and conventions above. Run `claude` from the repository root to start with that context. Ask it to read `README.md` before proposing changes to the design.

## License

By contributing, you agree that your contributions are licensed under the MIT License in [LICENSE](LICENSE).
