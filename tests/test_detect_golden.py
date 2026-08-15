"""Golden regression tests for detect_checkboxes.

Regenerate goldens after intentional detection changes:

    .venv/bin/python -c "
    from pathlib import Path
    import json, cv2
    from services.preprocessing import preprocess
    from services.checkbox_detection import detect_checkboxes

    golden = Path('tests/golden')
    golden.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path('test_images').glob('*.png')):
        image = cv2.imread(str(path))
        processed, _ = preprocess(image)
        boxes = detect_checkboxes(processed, 1.0)
        payload = [
            {'bbox': list(b.bbox), 'is_checked': b.is_checked}
            for b in boxes
        ]
        (golden / f'{path.stem}.json').write_text(json.dumps(payload, indent=2) + '\\n')
        print(path.name, len(payload))
    "
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import GOLDEN_DIR, TEST_IMAGES_DIR
from helpers import draw_empty_box

from services.checkbox_detection import detect_checkboxes
from services.checkbox_detection.geometry import iou
from services.preprocessing import preprocess

IOU_THRESHOLD = 0.8


def _load_golden(stem: str) -> list[dict]:
    path = GOLDEN_DIR / f"{stem}.json"
    return json.loads(path.read_text())


def _match_boxes(expected: list[dict], actual) -> None:
    assert len(actual) == len(expected), (
        f"box count mismatch: expected {len(expected)}, got {len(actual)}"
    )
    used: set[int] = set()
    for exp in expected:
        exp_bbox = tuple(exp["bbox"])
        best_i = None
        best_iou = -1.0
        for i, box in enumerate(actual):
            if i in used:
                continue
            score = iou(exp_bbox, box.bbox)
            if score > best_iou:
                best_iou = score
                best_i = i
        assert best_i is not None
        assert best_iou >= IOU_THRESHOLD, (
            f"no match for {exp_bbox}: best IoU={best_iou:.3f}"
        )
        assert actual[best_i].is_checked == exp["is_checked"], (
            f"is_checked mismatch near {exp_bbox}: "
            f"expected {exp['is_checked']}, got {actual[best_i].is_checked}"
        )
        used.add(best_i)


@pytest.mark.parametrize(
    "image_name",
    sorted(p.name for p in TEST_IMAGES_DIR.glob("*.png")),
)
def test_detect_matches_golden(image_name: str):
    stem = Path(image_name).stem
    image = cv2.imread(str(TEST_IMAGES_DIR / image_name))
    assert image is not None
    processed, _ = preprocess(image)
    boxes = detect_checkboxes(processed, scale_to_original=1.0)
    expected = _load_golden(stem)
    _match_boxes(expected, boxes)


def test_detect_checkboxes_scales_coordinates(white_gray):
    """scale_to_original multiplies bbox coords without changing detection logic."""
    # Large enough canvas so size filters accept a ~20px box.
    canvas = np.full((400, 800), 255, dtype=np.uint8)
    gray = draw_empty_box(canvas, 100, 100, size=20)
    # Draw a second box so clustering/recovery have company.
    gray = draw_empty_box(gray, 160, 100, size=20)
    gray = draw_empty_box(gray, 100, 140, size=20)
    gray = draw_empty_box(gray, 160, 140, size=20)

    boxes_1 = detect_checkboxes(gray, scale_to_original=1.0)
    boxes_2 = detect_checkboxes(gray, scale_to_original=2.0)
    assert len(boxes_1) == len(boxes_2)
    assert len(boxes_1) >= 1
    for a, b in zip(boxes_1, boxes_2, strict=True):
        assert b.bbox == tuple(int(round(v * 2.0)) for v in a.bbox)
        assert b.is_checked == a.is_checked
        assert b.confidence == a.confidence
        assert 0.0 <= a.confidence <= 1.0
