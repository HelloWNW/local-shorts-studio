# mcp-gateway service: MCP over Streamable HTTP on port 8096 (README §6, docs/mcp.md).
# Build context is the repo root (compose/mcp.yaml); Dockerfile.dockerignore keeps it to src/ + packaging.
# No GPU, no data volume: it only calls the orchestrator. Pinned dependencies: requirements.txt.
FROM python:3.12-slim-bookworm
WORKDIR /app
COPY services/mcp-gateway/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --no-deps .

RUN useradd --uid 10001 --create-home lss
USER lss
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
EXPOSE 8096
CMD ["python", "-m", "lss.mcp_gateway.service"]
