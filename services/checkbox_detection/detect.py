import cv2
import numpy as np

from config import (
    CHECKBOX_ASPECT_RATIO_MAX,
    CHECKBOX_ASPECT_RATIO_MIN,
    CHECKBOX_BORDER_DARK_THRESHOLD,
    CHECKBOX_INNER_INSET_RATIO,
    CHECKBOX_LEFT_MARGIN_RATIO,
    CHECKBOX_MAX_INTERIOR_FILL,
    CHECKBOX_MAX_SIDE_RATIO,
    CHECKBOX_MIN_EXTENT,
    CHECKBOX_MIN_SIDE_PX,
    CHECKBOX_MIN_SIDE_RATIO,
)
from schemas.checkbox import Box
from services.checkbox_detection.geometry import (
    border_dark_ratio,
    cluster_by_dominant_size,
    is_baseline_only_ghost,
    non_max_suppression,
    side_dark_ratios,
    touches_dark_banner,
)
from services.checkbox_detection.recovery import (
    complete_grid_gaps,
    recover_from_line_frames,
    recover_partial_frames,
)
from services.checkbox_detection.scoring import (
    boost_midtones,
    detection_confidence,
    is_checked,
    is_faint_checked,
)


def detect_checkboxes(processed: np.ndarray, scale_to_original: float) -> list[Box]:
    """Detect checkboxes and whether each is checked; coords scaled to the original image."""
    height, width = processed.shape[:2]
    min_side = max(CHECKBOX_MIN_SIDE_PX, int(round(width * CHECKBOX_MIN_SIDE_RATIO)))
    max_side = max(min_side + 2, int(round(width * CHECKBOX_MAX_SIDE_RATIO)))
    left_margin = int(width * CHECKBOX_LEFT_MARGIN_RATIO)
    boosted = boost_midtones(processed)

    binaries = [
        cv2.adaptiveThreshold(
            processed,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            15,
            8,
        ),
        cv2.adaptiveThreshold(
            processed,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY_INV,
            21,
            6,
        ),
    ]

    candidates: list[tuple[int, int, int, int, int, int, float]] = []
    seen: set[tuple[int, int, int, int]] = set()

    for binary in binaries:
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, box_w, box_h = cv2.boundingRect(contour)
            dedupe_key = (x // 2, y // 2, box_w, box_h)
            if dedupe_key in seen:
                continue

            if not (min_side <= box_w <= max_side and min_side <= box_h <= max_side):
                continue
            if not (
                CHECKBOX_ASPECT_RATIO_MIN <= box_w / box_h <= CHECKBOX_ASPECT_RATIO_MAX
            ):
                continue

            area = cv2.contourArea(contour)
            if area < CHECKBOX_MIN_EXTENT * box_w * box_h:
                continue

            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
            if len(approx) < 4 or len(approx) > 6:
                continue

            border_dark = border_dark_ratio(processed, x, y, box_w, box_h)
            if border_dark < CHECKBOX_BORDER_DARK_THRESHOLD:
                continue

            inset = max(2, int(min(box_w, box_h) * CHECKBOX_INNER_INSET_RATIO))
            interior = processed[
                y + inset : y + box_h - inset, x + inset : x + box_w - inset
            ]
            if interior.size == 0:
                continue
            interior_dark = float(np.mean(interior < 140))
            if interior_dark > CHECKBOX_MAX_INTERIOR_FILL:
                continue

            sides = side_dark_ratios(processed, x, y, box_w, box_h)
            strong_sides = sum(side >= 0.4 for side in sides)
            # Ink-filled letter fragments lack a frame. X-broken boxes often keep
            # a strong bottom edge plus one vertical side.
            if (
                interior_dark > 0.15
                and strong_sides < 3
                and not (
                    strong_sides >= 2
                    and sides[1] >= 0.7
                    and 0.20 <= interior_dark <= 0.45
                )
            ):
                continue
            # Baseline-only ghosts from horizontal rules (no printed verticals).
            if interior_dark <= 0.15 and is_baseline_only_ghost(sides):
                continue

            # Vertical section banners produce small dark glyphs that look square-ish.
            if x <= left_margin and box_w < 0.7 * ((min_side + max_side) / 2):
                continue
            # Boxes sitting on the dark left section bar (e.g. "NEIGHBORHOOD").
            if touches_dark_banner(processed, x, y, box_h):
                continue

            seen.add(dedupe_key)
            candidates.append((x, y, x + box_w, y + box_h, box_w, box_h, border_dark))

    clustered, median_width, median_height = cluster_by_dominant_size(
        candidates, min_side, max_side
    )

    # X marks often break square contours; recover those via H/V line morphology.
    if median_width and median_height:
        clustered.extend(
            recover_from_line_frames(
                processed,
                binaries[0],
                median_width,
                median_height,
                left_margin=left_margin,
            )
        )
        clustered = non_max_suppression(clustered)
        clustered.extend(
            complete_grid_gaps(
                processed,
                clustered,
                int(round(median_width)),
                int(round(median_height)),
                left_margin=left_margin,
            )
        )
        clustered = non_max_suppression(clustered)
        # X strokes and watermarks can erase one or two sides of the printed
        # frame; those boxes never survive the contour/line filters above.
        clustered.extend(
            recover_partial_frames(
                processed,
                boosted,
                binaries[0],
                clustered,
                int(round(median_width)),
                int(round(median_height)),
                left_margin=left_margin,
            )
        )

    merged = non_max_suppression(clustered)

    boxes: list[Box] = []
    for x1, y1, x2, y2 in merged:
        checked = is_checked(processed, x1, y1, x2, y2) or is_faint_checked(
            processed, boosted, x1, y1, x2, y2
        )
        confidence = round(detection_confidence(processed, x1, y1, x2, y2), 3)
        if scale_to_original != 1.0:
            x1 = int(round(x1 * scale_to_original))
            y1 = int(round(y1 * scale_to_original))
            x2 = int(round(x2 * scale_to_original))
            y2 = int(round(y2 * scale_to_original))
        boxes.append(
            Box(bbox=(x1, y1, x2, y2), is_checked=checked, confidence=confidence)
        )

    return boxes
