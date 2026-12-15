# session-login: controller + on-demand Xvnc/Chromium. Security design: docs/security/session-login.md.
# Build context is the repository root (compose/session-login.yaml).
FROM debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      chromium tigervnc-standalone-server matchbox-window-manager novnc \
      python3 python3-aiohttp python3-cryptography \
      fonts-noto-cjk fonts-noto-color-emoji ca-certificates \
 && apt-get clean \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd -g 10001 lss \
 && useradd -u 10001 -g 10001 -M -d /run/lss/home -s /usr/sbin/nologin lss \
 && mkdir -p /sessions /status /usage /requests /etc/chromium/policies/managed \
 && chown 10001:10001 /sessions /status /usage /requests \
 && chmod 0750 /sessions

COPY services/session-login/chromium-policy.json /etc/chromium/policies/managed/lss.json
COPY src/lss/__init__.py /opt/lss/lss/__init__.py
COPY src/lss/sessions /opt/lss/lss/sessions

ENV PYTHONPATH=/opt/lss \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/run/lss/home \
    LSS_RUN_DIR=/run/lss \
    LSS_SESSION_STORE=/sessions \
    LSS_SESSION_STATUS=/status

USER 10001:10001
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD ["python3", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3)"]
ENTRYPOINT ["python3", "-m", "lss.sessions.web"]
