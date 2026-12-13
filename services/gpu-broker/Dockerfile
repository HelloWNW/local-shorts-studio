# GPU broker: VRAM leases on port 8098. It only reads nvidia-smi (mounted by the NVIDIA runtime), no compute.
FROM python:3.12-slim-bookworm

RUN pip install --no-cache-dir "pydantic>=2.7,<3" "pyyaml>=6,<7"
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps . \
    && useradd --uid 10001 --create-home lss \
    && install -d -o lss -g lss -m 0700 /var/lib/lss-broker
USER lss
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
EXPOSE 8098
CMD ["python", "-m", "lss.gpu.server"]
