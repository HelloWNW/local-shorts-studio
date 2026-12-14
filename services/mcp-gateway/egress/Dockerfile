# Egress proxy for mcp-gateway: the same squid rules as session-login's, with an allowlist of one domain,
# the Cloudflare Access public keys the gateway needs to check tokens.
FROM alpine:3.25@sha256:69447917796609cfd4bc55d0e4989e311549510ca3c5ee4eb768e25dce5f78bc

RUN apk add --no-cache squid \
 && mkdir -p /etc/squid/lss
COPY services/session-login/egress/squid.conf /etc/squid/lss/squid.conf
COPY services/mcp-gateway/egress/allowlist.txt /etc/squid/lss/allowlist.txt

USER squid
EXPOSE 3128
ENTRYPOINT ["squid", "-N", "-f", "/etc/squid/lss/squid.conf"]
