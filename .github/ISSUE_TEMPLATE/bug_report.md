---
name: Bug report
about: Something in bench/ or setup.sh does not work as documented
title: "[bug] "
labels: bug
assignees: ""
---

## Summary

A short description of the problem.

## Steps to reproduce

1. Clone the repository and run `./setup.sh`
2. Run `...`
3. See error

## Expected behavior

What you expected to happen, and where the documentation says so (file and section).

## Actual behavior

What happened instead. Paste the relevant output, or the last 40 lines of the log. Use a code block.

## Environment

- OS and version (macOS, Linux distribution, or Windows with WSL2 and distribution):
- Python version (`python3 --version`):
- ffmpeg version (`ffmpeg -version | head -1`):
- Docker version, if using `run_candidate.sh` (`docker --version`):
- GPU model and driver version (`nvidia-smi --query-gpu=name,driver_version --format=csv,noheader`):
- llama.cpp image tag, if applicable:
- Commit or branch (`git rev-parse --short HEAD`):

## Additional context

Anything else that may help, such as a `results.jsonl` line or a `monitor-*.csv` excerpt.

> Before posting, redact hostnames, IP addresses, GPU UUIDs, usernames, and tokens.
