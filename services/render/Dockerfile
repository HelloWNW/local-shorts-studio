# render service (README §7.10): clip + subtitles + narration + sound effects -> out/final.mp4. HTTP API on port 8094.
# CPU only. Build context is the repo root; Dockerfile.dockerignore keeps it to src/, sounds/ and packaging.
# Same base as fetch and reframe. Debian's ffmpeg has libass, libx264 and loudnorm.
FROM python:3.12-slim-bookworm

# fonts-noto-cjk: Noto Sans CJK JP (ja). fonts-noto-core: Noto Sans (en). libass silently substitutes a missing
# font, so GET /health checks both families and render.json lists the fonts that were really used.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg fontconfig fonts-noto-cjk fonts-noto-core \
    && rm -rf /var/lib/apt/lists/* \
    && fc-cache -f

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY sounds ./sounds
RUN pip install --no-cache-dir . \
    && useradd --uid 10001 --create-home lss
USER lss
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LSS_BUILTIN_SOUNDS_DIR=/app/sounds \
    LSS_SOUNDS_DIR=/data/sounds \
    LSS_JOBS_DIR=/data/jobs \
    LSS_RENDER_PORT=8094
EXPOSE 8094
CMD ["python", "-m", "lss.render.service"]
