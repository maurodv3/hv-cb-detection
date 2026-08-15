# Checkbox detection approach

This writeup covers the detection approach, the tradeoffs we accepted, and known limitations of the current pipeline.

## Approach

`POST /detect` locates checkboxes on a scanned or photographed form and returns each box’s bounding box, checked/unchecked state, and a heuristic confidence score.

The labeled set is small: a handful of real forms (four golden images under `tests/golden/`), not a training dataset. A learned detector would underfit or overfit that set. A classical algorithm can be written and tuned against it.

**Decision:** own a deterministic OpenCV algorithm rather than train or buy a model.

```mermaid
flowchart LR
  upload[Uploaded form image]
  preprocess[OpenCV preprocess]
  detect[Contour plus geometry detect]
  score[Fill and X-pattern score]
  api[DetectResponse boxes]
  upload --> preprocess --> detect --> score --> api
```

The pipeline is:

1. **Preprocess** (`services/preprocessing.py`): grayscale, denoise, lighting flatten, deskew, perspective.
2. **Detect** (`services/checkbox_detection/detect.py`): adaptive thresholds, contours, geometric filters (size, aspect ratio, border darkness), then grid and partial-frame recovery.
3. **Score** (`services/checkbox_detection/scoring.py`): inner fill ratio plus an X-pattern heuristic for faint marks.

Tunable constants live in `config.py`. Golden tests in `tests/test_detect_golden.py` encode the expected boxes for the current samples.

## Tradeoffs

We optimized for a small sample set, ownership, and repeatable output. That means we accepted weaker generalization and more hand-tuned geometry.

- **Determinism over learned robustness.** The same image produces the same boxes: no sampling, no weight file, no model drift. Golden tests can assert exact counts, IoU, and `is_checked`. The cost is that unseen templates and mark styles are not “learned away”; they need new rules.
- **Ownership over time-to-any-form.** Thresholds and recovery rules live in this repo. A miss can be fixed by tightening a heuristic instead of collecting data, retraining, or waiting on a vendor. The cost is that covering many layouts or other field types is slow and brittle.
- **OpenCV in-process over a model or API.** OpenCV is an industry standard for document CV, already ships as `opencv-python-headless`, and fits the small Cloud Run footprint with near-zero inference cost and no images leaving our process. The cost is no vendor-maintained models and no promptable new field types.

Strategic risks of this choice:

- **Narrow task fit.** Geometry assumes square-ish printed frames of similar size. Expanding to other identification fields (signatures, dates, ID numbers, free text) would mean new heuristics, not a small config tweak.
- **Template rigidity.** Recovery already encodes form-specific patterns: left section banners, clustering around a median checkbox size, faint empty cells that keep only two sides. New templates, DPI, print quality, or checkbox styles can break filters faster than they can be generalized.
- **Maintenance cost scales with diversity.** Each new failure mode tends to add another special case (`recover_partial_frames`, `is_faint_checked`, banner filters). The algorithm can become too rigid for newer templates.

## Known limitations

- Quality is proven on a small set of forms; new templates and print quality are untested.
- The detector assumes typical printed square checkboxes. Other mark styles, sizes, or mixed fields on a page may be missed or misread.
- Checked vs empty can be wrong on unusual marks, faint ink, or noisy empty cells.
- Confidence is a heuristic, not a calibrated probability.
- The API returns boxes only: no labels, questions, or other field types (signatures, dates, IDs).
- Hard photos and busy form chrome (tables, rules, banners) can still produce misses or false positives.

## Alternatives considered

We considered three other paths. All need more data, budget, or a privacy trade we did not want to make yet. Details below; the comparison table summarizes them.

### A. Train our own neural network

Train a custom object detector (and optionally a checked/unchecked classifier) on labeled form crops.

**Tools we could use:** CVAT, Label Studio, Roboflow (labeling); Ultralytics YOLO, Detectron2, MMDetection, PyTorch or TensorFlow (training); LayoutLMv3, Donut (document models); Weights & Biases, MLflow, ONNX Runtime (tracking and serving).

**Compared with the current approach**

| | Own neural network | Current OpenCV pipeline |
| --- | --- | --- |
| Advantages | Better generalization across templates and mark styles once enough data exists. Easier to add new field types (boxes, radio buttons, stamps) in one model. Less hand-tuned geometry. | Works with a handful of samples. Same image always yields the same output. A miss is a config or heuristic change, not a retrain. |
| Disadvantages | Needs far more labeled samples than we have. Weights replace exact goldens with eval metrics. Iteration is label → train → evaluate. Ops cost: GPU training, model versioning, drift monitoring. | Weak generalization. New field types and templates need new rules. |

Poor fit until the dataset grows.

### B. Third-party form / document API

Call a vendor API that already extracts selection marks from forms (intelligent document processing).

**Market options:** AWS Textract, Google Document AI, Azure AI Document Intelligence, ABBYY Vantage, Veryfi, Nanonets, Mindee, Rossum.

This service already runs on GCP Cloud Run, so Document AI is the closest vendor-native option if we ever switch.

**Compared with the current approach**

| | Third-party form API | Current OpenCV pipeline |
| --- | --- | --- |
| Advantages | No training data required. Often handles many layouts and field types out of the box. Vendor maintains the models. Faster path to “any form” if quality is good enough. | We own the algorithm and the cost. Images stay in-process. We can surgically fix one template. Inference cost is near zero. |
| Disadvantages | Not owned: pricing, ToS, region, uptime, schema changes. Images leave our process (privacy / PII on inspection forms). Harder to fix one failing template. Per-page cost. Vendor lock-in. Less deterministic. | Covering many form types or other fields is slow and brittle. |

### C. Third-party AI model (VLM / foundation)

Call a vision-language or document model (hosted API or self-hosted weights) and parse structured output.

**Options:**

- Hosted VLMs: OpenAI GPT-4o / GPT-4.1 vision, Anthropic Claude with vision, Google Gemini
- Self-hosted / open weights: Qwen2-VL, Llama 3.2 Vision, Florence-2, PaddleOCR PP-Structure

**Compared with the current approach**

| | Third-party AI model | Current OpenCV pipeline |
| --- | --- | --- |
| Advantages | Little or no task-specific training. New fields can be described in a prompt. May handle messy photos and mixed field types without new geometry code. | Deterministic goldens. Precise contour-based boxes. No per-request model cost or GPU serving. No prompt or schema drift. |
| Disadvantages | Non-deterministic (same image can vary unless tightly constrained). Weaker spatial precision than contour geometry. Latency and cost per request. Hosted APIs send images off-box. Prompt/schema drift. Harder to golden-test. Self-hosting reduces privacy cost but adds GPU serving this service currently avoids. | Rigid on new templates. Poor fit for mixed identification fields without new heuristics. |

## Comparison summary

| Criterion | OpenCV (current) | Own neural network | Third-party form API | Third-party AI model |
| --- | --- | --- | --- | --- |
| Sample-data need | Low (current handful of forms) | High (labeled detector dataset) | None to start | None to start (prompting) |
| Determinism | Same image, same boxes | Versioned weights; eval metrics | Vendor-dependent | Low unless tightly constrained |
| Ownership / tunability | Full; edit `config.py` and heuristics | Full after we own data and training | Low; vendor models and schemas | Low for APIs; medium if self-hosted |
| Cost | Near-zero inference | GPU train + serve | Per page | Per request (API) or GPU (self-host) |
| Privacy | Images stay in-process | Images stay in-process | Images leave our process | Hosted: leave; self-host: stay |
| New templates / fields | Hard; more special cases | Good once data exists | Often good out of the box | Promptable, but boxes may be imprecise |

## When to revisit

Revisit this decision if any of the following become true:

- We need many form templates or non-checkbox fields (IDs, signatures, handwriting).
- False positives or negatives on new scans cannot be fixed without ever-growing special cases.
- We have enough labeled samples to train and evaluate a detector honestly.
- Privacy and cost of a vendor API are acceptable, and time-to-quality matters more than ownership.

Until then, keep the OpenCV pipeline and treat `config.py` plus the golden tests as the contract.
