# reframe service (issue #7): video + time range in a job bundle -> vertical 9:16 clip, HTTP API on port 8092.
# Build context is the repo root; Dockerfile.dockerignore keeps it to src/, third_party/openshorts/ and packaging.
#
# Base: Debian 12, not the CUDA image asr uses. torch's cu126 wheels bring their own CUDA 12.6 + cuDNN 9 (and still
# have kernels for Pascal), so a CUDA base would only duplicate them, and Ubuntu 22.04's ffmpeg 4.4 lacks `-fps_mode`,
# which the OpenShorts code uses. Debian's ffmpeg 5.1 has NVDEC/NVENC; the driver libraries come from the NVIDIA runtime.
FROM python:3.12-slim-bookworm

ARG UV_VERSION=0.11.28
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libegl1 libgles2 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir "uv==${UV_VERSION}"
ENV UV_SYSTEM_PYTHON=1 UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=2

# cu126 (default) or cpu.
ARG TORCH_VARIANT=cu126
# About 3 GB of wheels: the cache mount (not part of the image) keeps finished downloads, so a dropped connection
# costs one file and not the whole step.
RUN --mount=type=cache,target=/root/.cache/uv \
    for try in 1 2 3 4 5; do \
      uv pip install "torch==2.11.0+${TORCH_VARIANT}" "numpy==1.26.4" \
        --index "https://download.pytorch.org/whl/${TORCH_VARIANT}" --index-strategy unsafe-best-match && exit 0; \
      echo "torch install attempt ${try} failed"; sleep 5; \
    done; exit 1

WORKDIR /app
# --no-deps: requirements.txt is a full lock (see its header for what is left out on purpose).
COPY services/reframe/requirements.txt services/reframe/requirements-yolo.txt /tmp/
RUN --mount=type=cache,target=/root/.cache/uv \
    for try in 1 2 3 4 5; do \
      uv pip install --no-deps -r /tmp/requirements.txt && exit 0; \
      echo "requirements install attempt ${try} failed"; sleep 5; \
    done; exit 1

# Optional YOLO person fallback. ultralytics is AGPL-3.0: do not publish an image built with WITH_YOLO=1 without
# reading services/reframe/README.md (Licenses).
ARG WITH_YOLO=0
RUN --mount=type=cache,target=/root/.cache/uv if [ "${WITH_YOLO}" = "1" ]; then \
      uv pip install --no-deps "torchvision==0.26.0+${TORCH_VARIANT}" --index "https://download.pytorch.org/whl/${TORCH_VARIANT}" \
      && uv pip install --no-deps -r /tmp/requirements-yolo.txt; \
    fi

COPY pyproject.toml README.md ./
COPY src ./src
COPY third_party/openshorts ./third_party/openshorts
RUN uv pip install --no-cache --no-deps . \
    && useradd --uid 10001 --create-home lss
USER lss
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LSS_OPENSHORTS_DIR=/app/third_party/openshorts \
    YOLO_MODEL_PATH=/models/reframe/yolov8n.pt \
    YOLO_CONFIG_DIR=/tmp \
    YOLO_OFFLINE=true \
    MPLCONFIGDIR=/tmp/matplotlib \
    LSS_JOBS_DIR=/data/jobs \
    LSS_REFRAME_PORT=8092
EXPOSE 8092
CMD ["python", "-m", "lss.reframe.service"]
