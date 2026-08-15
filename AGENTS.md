# AGENTS.md

Checkbox detection API (FastAPI + OpenCV). `POST /detect` returns bounding boxes, checked/unchecked state, and a heuristic confidence. This is a **classical, deterministic pipeline**, not a trained model. Do not introduce ML, vendor document APIs, or VLMs unless the user explicitly asks.

Approach, tradeoffs, and when to revisit: [docs/checkbox-detection-approach.md](docs/checkbox-detection-approach.md). Deploy: [docs/deploy.md](docs/deploy.md). GitHub Actions: [docs/github-actions.md](docs/github-actions.md).

## Commands

```bash
./scripts/run_local.sh      # API on :8000 with ALLOW_DEBUG=true
./scripts/run_tests.sh      # ruff check + ruff format --check + pytest
./scripts/run_detect.sh     # POST every image in test_images/ (+ extra/)
./scripts/run_docker.sh     # containerized API; debug dumps disabled
```

Lint/format (Python 3.12, Ruff, line length 88, double quotes):

```bash
source .venv/bin/activate
ruff check --fix .
ruff format .
```

CI (`.github/workflows/ci.yml`) is the same: `ruff check`, `ruff format --check`, `pytest`. Deploy to Cloud Run runs only after CI succeeds on `main`/`master`.

## Layout

| Path | Role |
| --- | --- |
| `main.py` | FastAPI: `GET /status`, `POST /detect` |
| `config.py` | All tunable thresholds (size, fill, clustering, gamma) |
| `schemas/checkbox.py` | `Box` (`bbox`, `is_checked`, `confidence`) and `DetectResponse` |
| `services/validation.py` | Upload checks + optional downscale |
| `services/preprocessing.py` | Gray, denoise, lighting flatten, deskew, perspective |
| `services/checkbox_detection/detect.py` | Contours, geometry filters, recovery orchestration |
| `services/checkbox_detection/geometry.py` | IoU, NMS, size clustering, border/side darkness |
| `services/checkbox_detection/recovery.py` | Grid gaps, line frames, partial/faint frames |
| `services/checkbox_detection/scoring.py` | Fill ratio, X-pattern, faint-checked, confidence |
| `services/debug.py` | Annotated dumps under `debug_output/` |
| `tests/golden/` | Expected boxes for `test_images/img{1-4}.png` |
| `test_images/extra/` | Informal samples; **not** golden-tested |
| `infra/` | OpenTofu for GCP Cloud Run |

Request flow: validate → maybe downscale → preprocess → `detect_checkboxes` → optional debug dump → JSON.

## Detection contract

Golden tests (`tests/test_detect_golden.py`) are the behavioral contract. They assert box **count**, **IoU ≥ 0.8**, and **`is_checked`**. Confidence is not golden-checked.

- `bbox` is `(x1, y1, x2, y2)` in **original image** pixels. `scale_to_original` undoes processing downscale.
- Tunable constants live in `config.py`. Comments next to values encode why they exist (empty-cell noise vs faint marks, banner FPs, etc.). Prefer editing those over scattering new magic numbers.
- `recovery.py` is large and template-specific. New failure modes often become another special case. Prefer tightening an existing filter over adding a new recovery path. If a miss cannot be fixed without yet another one-off, say so rather than growing the algorithm blindly.
- Do not expand the API to labels, questions, signatures, dates, or other field types unless asked.

After an **intentional** detection change, regenerate goldens (snippet is also in `tests/test_detect_golden.py`):

```bash
.venv/bin/python -c "
from pathlib import Path
import json, cv2
from services.preprocessing import preprocess
from services.checkbox_detection import detect_checkboxes

golden = Path('tests/golden')
for path in sorted(Path('test_images').glob('*.png')):
    image = cv2.imread(str(path))
    processed, _ = preprocess(image)
    boxes = detect_checkboxes(processed, 1.0)
    payload = [{'bbox': list(b.bbox), 'is_checked': b.is_checked} for b in boxes]
    (golden / f'{path.stem}.json').write_text(json.dumps(payload, indent=2) + '\n')
    print(path.name, len(payload))
"
```

Only commit regenerated goldens when the new boxes are actually correct. Inspect `debug_output/` (or run `./scripts/run_detect.sh` with the local server) before treating a golden update as success.

## Changing detection quality

1. Reproduce with a local `POST /detect?debug=true` (needs `ALLOW_DEBUG=true`, which `run_local.sh` sets). Dumps go to `debug_output/` (gitignored). Green = checked, red = empty.
2. Add or extend a **unit** test with `tests/helpers.py` (`draw_empty_box`, `draw_filled_box`, `draw_x_mark`) when the bug is scoring/geometry. Use goldens for full-pipeline regressions.
3. Run `./scripts/run_tests.sh`. A detection tweak that breaks `img1`–`img4` is not done.
4. `test_images/extra/` can inform tuning but must not become the only target. Do not add a heuristic that helps one extra photo if it regresses goldens.

`confidence` is a frame-completeness heuristic in `[0, 1]`, not a calibrated probability. Do not document or test it as one.

## Code conventions

- Python 3.12+ typing (`tuple[int, int, int, int]`, `X | None`). Ruff selects `E, F, I, UP, B, SIM`. `E501` and FastAPI `B008` are ignored on purpose.
- Pytest `pythonpath = ["."]` — import `services.*`, `config`, `schemas.*` as in production. Synthetic canvases: `white_gray` fixture plus `tests/helpers.py`.
- Keep functions focused; match existing docstring style (one-line purpose).
- Do not add dependencies unless needed. Runtime: FastAPI, uvicorn, python-multipart, opencv-python-headless, numpy. Dev: pytest, ruff.
- Docker image copies only `config.py`, `main.py`, `schemas/`, `services/`. `ALLOW_DEBUG` is false in Docker and Cloud Run.

## Infra and secrets

Do not commit `infra/terraform.tfvars`, `infra/*.tfstate`, `infra/.terraform/`, `.env`, or `debug_output/`. Do not change Cloud Run region (`us-central1`), min instances (`0`), or auth model unless asked. WIF secrets live in GitHub Actions, not in the repo.

## Scope

Match the existing style. Do not refactor, rename, or reformat unrelated files. Do not add READMEs or extra docs unless asked. Prefer a small heuristic/config change over a new abstraction.
