import numpy as np

from config import (
    CHECKBOX_SIZE_CLUSTER_HEIGHT_TOL_DOWN,
    CHECKBOX_SIZE_CLUSTER_HEIGHT_TOL_UP,
    CHECKBOX_SIZE_CLUSTER_WIDTH_TOL,
    CHECKBOX_STRONG_BORDER_THRESHOLD,
    NMS_IOU_THRESHOLD,
)


def dark_fraction(values: np.ndarray, threshold: int) -> float:
    """Fraction of pixels darker than threshold (fast path for tiny slices)."""
    # count_nonzero avoids np.mean's per-call overhead; these tiny slices are
    # evaluated hundreds of thousands of times per page.
    return np.count_nonzero(values < threshold) / values.size


def border_dark_ratio(
    gray: np.ndarray, x: int, y: int, width: int, height: int
) -> float:
    """Dark-pixel fraction along the box perimeter (all four edges)."""
    peri_vals = np.concatenate(
        [
            gray[y, x : x + width],
            gray[y + height - 1, x : x + width],
            gray[y : y + height, x],
            gray[y : y + height, x + width - 1],
        ]
    )
    return dark_fraction(peri_vals, 160)


def side_dark_ratios(
    gray: np.ndarray, x: int, y: int, width: int, height: int
) -> list[float]:
    """Per-side dark ratios: top, bottom, left, right."""
    return [
        dark_fraction(gray[y, x : x + width], 150),
        dark_fraction(gray[y + height - 1, x : x + width], 150),
        dark_fraction(gray[y : y + height, x], 150),
        dark_fraction(gray[y : y + height, x + width - 1], 150),
    ]


def cluster_by_dominant_size(
    candidates: list[tuple[int, int, int, int, int, int, float]],
    min_side: int,
    max_side: int,
) -> tuple[list[tuple[int, int, int, int]], float | None, float | None]:
    """Keep candidates near the dominant checkbox width/height; return that size."""
    if not candidates:
        return [], None, None

    strong = [
        c for c in candidates if c[6] >= CHECKBOX_STRONG_BORDER_THRESHOLD
    ] or candidates
    widths = [c[4] for c in strong]
    hist, bins = np.histogram(widths, bins=np.arange(min_side, max_side + 2))
    peak = int(bins[int(np.argmax(hist))])
    near_peak = [c for c in strong if abs(c[4] - peak) <= 2]
    median_width = (
        float(np.median([c[4] for c in near_peak])) if near_peak else float(peak)
    )
    median_height = (
        float(np.median([c[5] for c in near_peak])) if near_peak else median_width
    )

    width_tol = max(2.0, CHECKBOX_SIZE_CLUSTER_WIDTH_TOL * median_width)
    max_height = median_height + max(
        1.0, CHECKBOX_SIZE_CLUSTER_HEIGHT_TOL_UP * median_height
    )
    min_height = median_height - max(
        2.0, CHECKBOX_SIZE_CLUSTER_HEIGHT_TOL_DOWN * median_height
    )

    clustered = [
        (x1, y1, x2, y2)
        for x1, y1, x2, y2, bw, bh, _ in candidates
        if abs(bw - median_width) <= width_tol and min_height <= bh <= max_height
    ]
    return clustered, median_width, median_height


def is_baseline_only_ghost(sides: list[float]) -> bool:
    """Horizontal rule alone can look like an empty checkbox bottom edge."""
    top, bottom, left, right = sides
    return bottom >= 0.7 and top < 0.35 and left < 0.35 and right < 0.35


def touches_dark_banner(gray: np.ndarray, x: int, y: int, height: int) -> bool:
    """True when the box sits on a dark vertical section label bar."""
    if x <= 1:
        return True
    strip = gray[y : y + height, max(0, x - 8) : x]
    if strip.size == 0:
        return False
    # Banner edge + antialias often sits near ~110–130 gray.
    return float(np.mean(strip)) < 140.0


def iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Intersection-over-union for axis-aligned boxes (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_width = max(0, inter_x2 - inter_x1)
    inter_height = max(0, inter_y2 - inter_y1)
    intersection = inter_width * inter_height
    if intersection == 0:
        return 0.0

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def non_max_suppression(
    boxes: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Drop overlapping boxes, keeping larger ones first."""
    if not boxes:
        return []

    boxes = sorted(
        boxes, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]), reverse=True
    )
    kept: list[tuple[int, int, int, int]] = []

    for box in boxes:
        if all(iou(box, kept_box) < NMS_IOU_THRESHOLD for kept_box in kept):
            kept.append(box)

    return kept
