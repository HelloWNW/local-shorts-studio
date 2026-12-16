# orchestrator service: job queue + stage runner, HTTP API on port 8095 (README §4, §6).
# Build context is the repo root (compose/compose.yaml); Dockerfile.dockerignore keeps it to src/ + packaging.
# CPU only. ffmpeg: frame sampling (lss.brain, lss.ocr), time-stretching narration lines and converting uploaded sounds
# (lss.sounds) run in this process. sounds/: the built-in clips, listed and played by the class editor.
FROM python:3.12-slim-bookworm
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# ocr stage (lss.ocr, docs/ocr.md): pinned RapidOCR + ONNX Runtime, and the two PP-OCR models that are not in the
# rapidocr wheel (detector tiny, Korean recogniser), checked by sha256. Nothing is downloaded at run time.
COPY services/orchestrator/requirements-ocr.txt /tmp/requirements-ocr.txt
RUN pip install --no-cache-dir --no-deps -r /tmp/requirements-ocr.txt && rm /tmp/requirements-ocr.txt
COPY services/orchestrator/fetch_ocr_models.py /tmp/fetch_ocr_models.py
RUN python /tmp/fetch_ocr_models.py /opt/lss-ocr && rm /tmp/fetch_ocr_models.py
ENV LSS_OCR_MODELS_DIR=/opt/lss-ocr

COPY pyproject.toml README.md ./
COPY src ./src
COPY sounds ./sounds
RUN pip install --no-cache-dir .

RUN useradd --uid 10001 --create-home lss && install -d -o lss /library
USER lss
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LSS_JOBS_DIR=/data/jobs \
    LSS_BUILTIN_SOUNDS_DIR=/app/sounds \
    LSS_SOUNDS_DIR=/data/sounds \
    LSS_CONFIG=/config/config.yaml
EXPOSE 8095
# nice: its ffmpeg steps (probe, frames) give way to everything else on the host
CMD ["nice", "-n", "10", "python", "-m", "lss.orchestrator.service"]
