#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

URL="${URL:-http://localhost:8000/detect?debug=true}"

shopt -s nullglob
images=(
  test_images/*.{png,jpg,jpeg,PNG,JPG,JPEG}
  test_images/extra/*.{png,jpg,jpeg,PNG,JPG,JPEG}
)
shopt -u nullglob

if [[ ${#images[@]} -eq 0 ]]; then
  echo "No images found in test_images/ or test_images/extra/" >&2
  exit 1
fi

for image in "${images[@]}"; do
  echo "=== ${image} ==="
  curl -sS -X POST "$URL" -F "file=@${image}"
  echo
done
