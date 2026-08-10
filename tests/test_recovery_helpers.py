from services.checkbox_detection.geometry import is_baseline_only_ghost
from services.checkbox_detection.recovery import estimate_pitches
from services.checkbox_detection.scoring import frame_accepts


def test_estimate_pitches_regular_grid():
    # 2x3 grid: horizontal pitch 50, vertical pitch 20
    boxes = [
        (10, 10, 30, 30),
        (60, 10, 80, 30),
        (110, 10, 130, 30),
        (10, 30, 30, 50),
        (60, 30, 80, 50),
        (110, 30, 130, 50),
    ]
    pitches_x, pitches_y = estimate_pitches(boxes)
    assert 50 in pitches_x
    assert 20 in pitches_y


def test_estimate_pitches_empty():
    assert estimate_pitches([]) == ([], [])


def test_estimate_pitches_too_few_neighbors():
    # Single pair is not enough (modes require count >= 2)
    boxes = [(10, 10, 30, 30), (60, 10, 80, 30)]
    pitches_x, pitches_y = estimate_pitches(boxes)
    assert pitches_x == []
    assert pitches_y == []


def test_frame_accepts_loose_mode():
    sides = [0.5, 0.5, 0.5, 0.5]
    assert frame_accepts(0.5, sides, mode="loose")


def test_baseline_ghost_helper_exported_for_recovery():
    assert is_baseline_only_ghost([0.2, 0.85, 0.2, 0.2])
