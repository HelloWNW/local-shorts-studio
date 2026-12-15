# fetch service (issue #21): URL -> ingest bundle in /data/jobs/<job_id>/src/, HTTP API on port 8090.
# Build context is the repo root (see compose/compose.yaml); .dockerignore keeps it to src/ + packaging.
# deno: JS runtime yt-dlp needs for YouTube. ffmpeg: merges separate video and audio streams.
FROM denoland/deno:bin-2.9.9 AS deno

FROM python:3.12-slim-bookworm
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=deno /deno /usr/local/bin/deno

WORKDIR /app
COPY docker/fetch/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -r /tmp/requirements.txt '.[fetch]'

RUN useradd --uid 10001 --create-home lss \
    && mkdir -p /session-usage && chown lss /session-usage  # a new usage volume takes this owner
USER lss
ENV PYTHONUNBUFFERED=1 \
    XDG_CACHE_HOME=/tmp/cache \
    LSS_JOBS_DIR=/data/jobs \
    LSS_FETCH_PORT=8090
EXPOSE 8090
CMD ["python", "-m", "lss.fetch.server"]
