import cv2
import numpy as np

from config import (
    CHECKBOX_INNER_INSET_RATIO,
    CHECKED_FILL_THRESHOLD,
    CHECKED_PIXEL_THRESHOLD,
    FAINT_BOOST_GAMMA,
)
from services.checkbox_detection.geometry import (
    border_dark_ratio,
    dark_fraction,
    side_dark_ratios,
)


def boost_midtones(gray: np.ndarray) -> np.ndarray:
    """Gamma-darken light-gray print so faint frames/marks pass darkness thresholds."""
    lut = (255.0 * (np.arange(256) / 255.0) ** FAINT_BOOST_GAMMA).astype(np.uint8)
    return cv2.LUT(gray, lut)


def inner_fill_ratio(
    processed: np.ndarray, x1: int, y1: int, x2: int, y2: int
) -> float:
    """Dark-pixel fraction inside the box after insetting past the frame."""
    width = x2 - x1
    height = y2 - y1
    inset_x = max(2, int(width * CHECKBOX_INNER_INSET_RATIO))
    inset_y = max(2, int(height * CHECKBOX_INNER_INSET_RATIO))

    inner_x1 = x1 + inset_x
    inner_y1 = y1 + inset_y
    inner_x2 = x2 - inset_x
    inner_y2 = y2 - inset_y
    if inner_x2 <= inner_x1 or inner_y2 <= inner_y1:
        return 0.0

    roi = processed[inner_y1:inner_y2, inner_x1:inner_x2]
    return dark_fraction(roi, CHECKED_PIXEL_THRESHOLD)


def is_checked(processed: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> bool:
    """True when inner dark fill exceeds the checked threshold."""
    return inner_fill_ratio(processed, x1, y1, x2, y2) > CHECKED_FILL_THRESHOLD


def x_pattern_score(gray: np.ndarray, x: int, y: int, width: int, height: int) -> float:
    """Score how X-like the interior is (diagonals/center dark, edge midpoints light)."""
    inset = 2
    roi = (
        gray[y + inset : y + height - inset, x + inset : x + width - inset] < 160
    ).astype(float)
    if roi.size == 0:
        return 0.0
    rows, cols = roi.shape
    t = max(2, rows // 3)
    s = max(2, cols // 3)

    def cell(r1: int, r2: int, c1: int, c2: int) -> float:
        """Mean darkness in a sub-rectangle of the ROI."""
        block = roi[r1:r2, c1:c2]
        return float(np.mean(block)) if block.size else 0.0

    diag = np.mean(
        [
            cell(0, t, 0, s),
            cell(0, t, cols - s, cols),
            cell(rows - t, rows, 0, s),
            cell(rows - t, rows, cols - s, cols),
            cell(t, rows - t, s, cols - s),
        ]
    )
    edge = np.mean(
        [
            cell(0, t, s, cols - s),
            cell(rows - t, rows, s, cols - s),
            cell(t, rows - t, 0, s),
            cell(t, rows - t, cols - s, cols),
        ]
    )
    return float(diag - edge)


def is_faint_checked(
    gray: np.ndarray, boosted: np.ndarray, x1: int, y1: int, x2: int, y2: int
) -> bool:
    """True for watermark-bleached X marks recovered via boosted fill + X pattern."""
    fill_boosted = inner_fill_ratio(boosted, x1, y1, x2, y2)
    if not (CHECKED_FILL_THRESHOLD < fill_boosted <= 0.60):
        return False
    width = x2 - x1
    height = y2 - y1
    return (
        x_pattern_score(boosted, x1, y1, width, height) >= 0.15
        and x_pattern_score(gray, x1, y1, width, height) >= 0.10
    )


def detection_confidence(gray: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
    """Heuristic 0–1 score from frame completeness (not a calibrated probability)."""
    width = x2 - x1
    height = y2 - y1
    if width <= 0 or height <= 0:
        return 0.0
    border = border_dark_ratio(gray, x1, y1, width, height)
    sides = side_dark_ratios(gray, x1, y1, width, height)
    mean_sides = float(np.mean(sides))
    strong = sum(side >= 0.4 for side in sides) / 4.0
    return float(np.clip(0.4 * mean_sides + 0.35 * border + 0.25 * strong, 0.0, 1.0))


def best_frame(
    gray: np.ndarray, x: int, y: int, width: int, height: int, radius: int = 3
) -> tuple[float, list[float], int, int] | None:
    """Slide a small window to find the offset with the strongest four-sided frame."""
    best: tuple[float, list[float], int, int] | None = None
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            xx, yy = x + dx, y + dy
            if (
                xx < 0
                or yy < 0
                or xx + width >= gray.shape[1]
                or yy + height >= gray.shape[0]
            ):
                continue
            sides = side_dark_ratios(gray, xx, yy, width, height)
            mean_sides = float(np.mean(sides))
            if best is None or mean_sides > best[0]:
                best = (mean_sides, sides, xx, yy)
    return best


def frame_accepts(
    mean_sides: float, sides: list[float], *, mode: str = "strict"
) -> bool:
    """Whether side darkness scores look like a real checkbox frame for the given mode."""
    if mode == "loose":
        return (
            mean_sides >= 0.50
            and sum(side >= 0.35 for side in sides) >= 3
            and min(sides) >= 0.25
        )
    if mode == "checked_strong":
        return (
            mean_sides >= 0.65
            and sum(side >= 0.4 for side in sides) >= 3
            and min(sides) >= 0.28
        )
    if mode == "faint_empty":
        # End-of-column empties often keep only one horizontal + left edge
        # (Growth Rapid is bottom+left; other faint cells are top+left).
        top, bottom, left, right = sides
        return (
            mean_sides >= 0.45
            and left >= 0.7
            and (top >= 0.7 or bottom >= 0.7)
            and max(top, bottom, right) >= 0.15
        )
    return (
        mean_sides >= 0.55
        and sum(side >= 0.35 for side in sides) >= 3
        and min(sides) >= 0.25
    )


def horizontally_isolated(
    gray: np.ndarray, x: int, y: int, width: int, height: int
) -> bool:
    """Whitespace on both sides; running text and table content fail this."""
    y1, y2 = y + height // 4, y + 3 * height // 4
    left = gray[y1:y2, max(0, x - 8) : max(0, x - 3)]
    right = gray[y1:y2, x + width + 3 : x + width + 8]
    left_dark = float(np.mean(left < 150)) if left.size else 1.0
    right_dark = float(np.mean(right < 150)) if right.size else 1.0
    return left_dark < 0.3 and right_dark < 0.3
