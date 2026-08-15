import numpy as np
from helpers import draw_empty_box, draw_filled_box, draw_x_mark

from services.checkbox_detection.scoring import (
    detection_confidence,
    frame_accepts,
    inner_fill_ratio,
    is_checked,
    x_pattern_score,
)


def test_inner_fill_ratio_empty_box(white_gray):
    gray = draw_empty_box(white_gray, 10, 10, size=20)
    assert inner_fill_ratio(gray, 10, 10, 30, 30) < 0.05


def test_inner_fill_ratio_filled_box(white_gray):
    gray = draw_filled_box(white_gray, 10, 10, size=20)
    assert inner_fill_ratio(gray, 10, 10, 30, 30) > 0.5


def test_is_checked_empty_vs_filled(white_gray):
    empty = draw_empty_box(white_gray, 10, 10, size=20)
    filled = draw_filled_box(white_gray, 10, 10, size=20)
    assert not is_checked(empty, 10, 10, 30, 30)
    assert is_checked(filled, 10, 10, 30, 30)


def test_x_pattern_score_higher_for_x_than_empty(white_gray):
    empty = draw_empty_box(white_gray, 10, 10, size=24)
    marked = draw_x_mark(white_gray, 10, 10, size=24)
    assert x_pattern_score(marked, 10, 10, 24, 24) > x_pattern_score(
        empty, 10, 10, 24, 24
    )
    assert x_pattern_score(marked, 10, 10, 24, 24) > 0.1


def test_frame_accepts_strict_mode():
    sides = [0.7, 0.7, 0.7, 0.7]
    assert frame_accepts(0.7, sides, mode="strict")
    assert not frame_accepts(0.4, sides, mode="strict")


def test_frame_accepts_faint_empty_mode():
    # top + left strong, typical remnant empty cell
    sides = [0.8, 0.2, 0.8, 0.2]
    assert frame_accepts(float(np.mean(sides)), sides, mode="faint_empty")
    # bottom-only rule should fail
    ghost = [0.1, 0.9, 0.1, 0.1]
    assert not frame_accepts(float(np.mean(ghost)), ghost, mode="faint_empty")


def test_frame_accepts_checked_strong_mode():
    sides = [0.7, 0.7, 0.7, 0.7]
    assert frame_accepts(0.7, sides, mode="checked_strong")
    weak = [0.4, 0.4, 0.4, 0.4]
    assert not frame_accepts(0.4, weak, mode="checked_strong")


def test_detection_confidence_higher_for_full_frame(white_gray):
    empty = draw_empty_box(white_gray, 10, 10, size=20)
    assert 0.0 < detection_confidence(empty, 10, 10, 30, 30) <= 1.0
    assert detection_confidence(empty, 10, 10, 30, 30) > detection_confidence(
        white_gray, 10, 10, 30, 30
    )
