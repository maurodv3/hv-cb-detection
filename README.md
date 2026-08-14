# HV

Checkbox detection API for form images. Upload an image to `/detect` and get back bounding boxes with checked/unchecked state.

## Requirements

- Python 3.12+
- Docker (optional, for containerized runs)

## Run locally

```bash
./scripts/run_local.sh
```

The API listens on [http://localhost:8000](http://localhost:8000).

- Health check: `GET /status`
- Detect: `POST /detect` with a multipart `file` field (PNG or JPEG)

Example:

```bash
curl -X POST "http://localhost:8000/detect" \
  -F "file=@test_images/img1.png"
```

Add `?debug=true` to write annotated debug images under `debug_output/` (local only; ignored in Docker/deployed).

## Run with Docker

```bash
./scripts/run_docker.sh
```

The container serves the same API on port 8000.

## Run tests

```bash
./scripts/run_tests.sh
```

This installs deps, runs `ruff check` / `ruff format --check`, then `pytest`.

To auto-fix lint and formatting:

```bash
source .venv/bin/activate
ruff check --fix .
ruff format .
```

Deploy and infrastructure docs: [docs/deploy.md](docs/deploy.md).
