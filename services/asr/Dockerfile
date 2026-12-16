# asr service (issue #23): audio/video in a job bundle -> timed source-language subtitles, HTTP API on port 8091.
# Build context is the repo root (compose/compose.yaml); Dockerfile.dockerignore keeps it to src/ + packaging.
# CUDA 12.4 + cuDNN 9 runtime: works on Pascal (int8) and newer GPUs (driver with CUDA 12.4 support), and on CPU.
# Model weights are NOT in the image: they are read from the models volume ($HF_HOME, offline).
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ARG UV_VERSION=0.11.28
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3-pip ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && pip3 install --no-cache-dir "uv==${UV_VERSION}"

# Python 3.12 (the package needs it; Ubuntu 22.04 ships 3.10), managed by uv in /opt.
ENV UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy UV_NO_CACHE=1
RUN uv venv /opt/venv --python 3.12
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH

WORKDIR /app
# Speaker detection (lss.asr.voices) runs on the CPU: the CPU wheels of torch, from PyTorch's own index.
RUN uv pip install torch==2.8.0 torchaudio==2.8.0 torchcodec==0.7.0 --index-url https://download.pytorch.org/whl/cpu
COPY services/asr/requirements.txt /tmp/requirements.txt
RUN uv pip install -r /tmp/requirements.txt
COPY pyproject.toml README.md ./
COPY src ./src
RUN uv pip install -r /tmp/requirements.txt '.[asr]'

RUN useradd --uid 10001 --create-home lss
USER lss
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models/hf \
    HF_HUB_OFFLINE=1 \
    PYANNOTE_METRICS_ENABLED=0 \
    LSS_JOBS_DIR=/data/jobs \
    LSS_ASR_PORT=8091
EXPOSE 8091
CMD ["python", "-m", "lss.asr.service"]
