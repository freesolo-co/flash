#!/bin/bash
# Issue or renew the serve.freesolo.co / serve-dev.freesolo.co certificate (DNS-01 through
# Cloudflare; the token is in /etc/flash-serving/cloudflare.env) and hand it to Caddy.
# Installed as /usr/local/bin/flash-serving-cert-renew, run weekly by flash-serving-cert.timer.
set -euo pipefail
action=renew
[[ -f /etc/flash-serving/lego/certificates/serve.freesolo.co.crt ]] || action=run
docker run --rm --env-file /etc/flash-serving/cloudflare.env -v /etc/flash-serving/lego:/data \
    goacme/lego:v4.25.2 --path /data --accept-tos --email ops@freesolo.co --dns cloudflare \
    --dns.resolvers 1.1.1.1:53 -d serve.freesolo.co -d serve-dev.freesolo.co \
    "$action" $([[ $action == renew ]] && echo --days 30)
install -d -m 750 -o root -g caddy /etc/caddy/certs
install -m 640 -o root -g caddy /etc/flash-serving/lego/certificates/serve.freesolo.co.crt /etc/caddy/certs/serve.crt
install -m 640 -o root -g caddy /etc/flash-serving/lego/certificates/serve.freesolo.co.key /etc/caddy/certs/serve.key
systemctl reload caddy
