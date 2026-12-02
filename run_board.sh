#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
name=rk3576-modnet-service
if docker container inspect "$name" >/dev/null 2>&1; then
  docker start "$name" >/dev/null
else
  docker build -t rk3576-modnet:app .
  docker run -d --name "$name" --restart unless-stopped --device /dev/dri \
    -v "$PWD:/workspace" -p "${MODNET_PORT:-8094}:8093" rk3576-modnet:app
fi
echo "MODNet is available at http://<board-ip>:${MODNET_PORT:-8094}"
docker logs --tail 12 "$name"
