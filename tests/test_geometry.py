import numpy as np
import pytest

from services.checkbox_detection.geometry import (
    dark_fraction,
    iou,
    is_baseline_only_ghost,
    non_max_suppression,
)


def test_iou_no_overlap():
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_iou_identical():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0


def test_iou_partial_overlap():
    # 5x10 overlap of two 10x10 boxes -> intersection 50, union 150
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_iou_containment():
    assert iou((0, 0, 20, 20), (5, 5, 10, 10)) == pytest.approx(25 / 400)


def test_iou_zero_area():
    assert iou((0, 0, 0, 10), (0, 0, 10, 10)) == 0.0


def test_non_max_suppression_keeps_larger():
    # High overlap so IoU exceeds NMS_IOU_THRESHOLD (0.3).
    small = (0, 0, 10, 10)
    large = (1, 1, 12, 12)
    kept = non_max_suppression([small, large])
    assert kept == [large]


def test_non_max_suppression_keeps_non_overlapping():
    a = (0, 0, 10, 10)
    b = (50, 50, 60, 60)
    kept = non_max_suppression([a, b])
    assert set(kept) == {a, b}


def test_non_max_suppression_empty():
    assert non_max_suppression([]) == []


def test_dark_fraction_all_dark():
    values = np.zeros(10, dtype=np.uint8)
    assert dark_fraction(values, 128) == 1.0


def test_dark_fraction_all_light():
    values = np.full(10, 255, dtype=np.uint8)
    assert dark_fraction(values, 128) == 0.0


def test_dark_fraction_mixed():
    values = np.array([0, 0, 200, 200], dtype=np.uint8)
    assert dark_fraction(values, 128) == 0.5


def test_is_baseline_only_ghost_true():
    assert is_baseline_only_ghost([0.1, 0.9, 0.1, 0.1])


def test_is_baseline_only_ghost_false_full_frame():
    assert not is_baseline_only_ghost([0.8, 0.8, 0.8, 0.8])
