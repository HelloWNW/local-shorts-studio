# monitor service: read-only pipeline monitor on port 8097 (docs/monitor.md). No compute: it reads nvidia-smi
# (mounted by the NVIDIA runtime), the job folders and the GPU broker. ffmpeg makes one small frame per video.
# Build context is the repo root (compose/monitor.yaml). Icons are our own drawings: no logos go into the image.
FROM python:3.12-slim-bookworm
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
RUN pip install --no-cache-dir "pydantic>=2.7,<3" "pyyaml>=6,<7" "cryptography>=43,<47"
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps . \
    && useradd --uid 10001 --create-home lss
USER lss
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
EXPOSE 8097
CMD ["nice", "-n", "10", "python", "-m", "lss.monitor.server"]
