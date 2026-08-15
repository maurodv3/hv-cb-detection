# HV

Checkbox detection API for form images. Upload an image to `/detect` and get back bounding boxes with checked/unchecked state.

## Approach

This service uses a classical OpenCV pipeline (preprocess, contour geometry, fill/X-pattern scoring) rather than a trained model or vendor API. The choice was driven by a small labeled sample set: the algorithm is deterministic, owned by us, and quick to adjust.

Approach, tradeoffs, known limitations, and alternatives: [docs/checkbox-detection-approach.md](docs/checkbox-detection-approach.md).

## Demo

Live service: [https://hv-cb-detection-299528812964.us-central1.run.app](https://hv-cb-detection-299528812964.us-central1.run.app)

The deployed instance is serverless, so a small cold-start delay may apply on the first request.

```bash
curl -X POST "https://hv-cb-detection-299528812964.us-central1.run.app/detect" \
  -F "file=@img.png"
```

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

This installs deps, runs `ruff check` / `ruff format --check`, then `pytest`. GitHub Actions **CI** runs the same checks on every pull request and on pushes to `main` / `master`.

To auto-fix lint and formatting:

```bash
source .venv/bin/activate
ruff check --fix .
ruff format .
```



## GitHub Actions

**CI** (lint, format, tests) runs on pull requests and on `main` / `master`. **Deploy** builds the image and updates Cloud Run only after CI succeeds on those branches, or when you run the workflow manually.

Workflows, secrets, and WIF: [docs/github-actions.md](docs/github-actions.md).

## Deploy

Infrastructure is Google Cloud Run, managed with OpenTofu under `infra/`. Images are built and pushed by GitHub Actions (Workload Identity Federation). The service scales to zero and is publicly invokable.

Full setup (GCP project, state bucket, `tofu apply`, GitHub secrets, smoke test): [docs/deploy.md](docs/deploy.md).