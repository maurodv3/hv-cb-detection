#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

IMAGE_NAME="homevision"
PORT="8000"

docker build -t "$IMAGE_NAME" .
docker run --rm -p "${PORT}:${PORT}" "$IMAGE_NAME"
