# tts service: Irodori-TTS v5 behind our supervisor (src/lss/tts/service.py), HTTP API on port 8093.
# Build context is the repo root (compose/compose.yaml); Dockerfile.dockerignore keeps it to src/ + packaging.
# torch 2.10 cu126 runs on Pascal (sm_61) and newer, and on CPU. It brings its own CUDA 12.6 libraries.
# Model weights are NOT in the image: they are read from the models volume ($HF_HOME, offline).
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ARG UV_VERSION=0.11.28
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3-pip ca-certificates libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && pip3 install --no-cache-dir "uv==${UV_VERSION}"

# Python 3.12 (Ubuntu 22.04 ships 3.10), managed by uv in /opt.
# The torch wheels are large: long timeout, few parallel downloads, and a build cache that keeps finished wheels.
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600 UV_HTTP_CONNECT_TIMEOUT=120 UV_HTTP_RETRIES=12 UV_CONCURRENT_DOWNLOADS=3
RUN uv venv /opt/venv --python 3.12
# Empty LD_LIBRARY_PATH: the base image's CUDA 12.4 libraries must not shadow torch's own 12.6 ones.
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH LD_LIBRARY_PATH=

WORKDIR /app
COPY services/tts/requirements-torch.txt /tmp/requirements-torch.txt
RUN --mount=type=cache,target=/root/.cache/uv uv pip install -r /tmp/requirements-torch.txt \
        --extra-index-url https://download.pytorch.org/whl/cu126  # uv tries extra indexes before PyPI
COPY services/tts/requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --no-deps -r /tmp/requirements.txt
# Fail the build, not the first request, if a dropped dependency or the Pascal kernels are missing.
RUN python -c "import torch, audiotools, dacvae, irodori_tts.inference_runtime, silentcipher, irodori_openai_tts.config; a = torch._C._cuda_getArchFlags(); print(a); assert 'sm_60' in a or 'sm_61' in a"

COPY pyproject.toml README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv pip install .

RUN useradd --uid 10001 --create-home lss
USER lss
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models/hf \
    HF_HUB_OFFLINE=1 \
    LSS_TTS_PORT=8093
EXPOSE 8093
CMD ["python", "-m", "lss.tts.service"]
