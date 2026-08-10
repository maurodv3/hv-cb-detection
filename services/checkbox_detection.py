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
    CHECKBOX_SIZE_CLUSTER_HEIGHT_TOL_DOWN,
    CHECKBOX_SIZE_CLUSTER_HEIGHT_TOL_UP,
    CHECKBOX_SIZE_CLUSTER_WIDTH_TOL,
    CHECKBOX_STRONG_BORDER_THRESHOLD,
    CHECKED_FILL_THRESHOLD,
    CHECKED_PIXEL_THRESHOLD,
    FAINT_BOOST_GAMMA,
    NMS_IOU_THRESHOLD,
)
from schemas.checkbox import Box


def detect_checkboxes(processed: np.ndarray, scale_to_original: float) -> list[Box]:
    """Detect checkboxes and whether each is checked; coords scaled to the original image."""
    height, width = processed.shape[:2]
    min_side = max(CHECKBOX_MIN_SIDE_PX, int(round(width * CHECKBOX_MIN_SIDE_RATIO)))
    max_side = max(min_side + 2, int(round(width * CHECKBOX_MAX_SIDE_RATIO)))
    left_margin = int(width * CHECKBOX_LEFT_MARGIN_RATIO)
    boosted = _boost_midtones(processed)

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
            if not (CHECKBOX_ASPECT_RATIO_MIN <= box_w / box_h <= CHECKBOX_ASPECT_RATIO_MAX):
                continue

            area = cv2.contourArea(contour)
            if area < CHECKBOX_MIN_EXTENT * box_w * box_h:
                continue

            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
            if len(approx) < 4 or len(approx) > 6:
                continue

            border_dark = _border_dark_ratio(processed, x, y, box_w, box_h)
            if border_dark < CHECKBOX_BORDER_DARK_THRESHOLD:
                continue

            inset = max(2, int(min(box_w, box_h) * CHECKBOX_INNER_INSET_RATIO))
            interior = processed[y + inset : y + box_h - inset, x + inset : x + box_w - inset]
            if interior.size == 0:
                continue
            interior_dark = float(np.mean(interior < 140))
            if interior_dark > CHECKBOX_MAX_INTERIOR_FILL:
                continue

            sides = _side_dark_ratios(processed, x, y, box_w, box_h)
            strong_sides = sum(side >= 0.4 for side in sides)
            # Ink-filled letter fragments lack a frame. X-broken boxes often keep
            # a strong bottom edge plus one vertical side.
            if interior_dark > 0.15 and strong_sides < 3:
                if not (
                    strong_sides >= 2
                    and sides[1] >= 0.7
                    and 0.20 <= interior_dark <= 0.45
                ):
                    continue
            # Baseline-only ghosts from horizontal rules (no printed verticals).
            if interior_dark <= 0.15 and _is_baseline_only_ghost(sides):
                continue

            # Vertical section banners produce small dark glyphs that look square-ish.
            if x <= left_margin and box_w < 0.7 * ((min_side + max_side) / 2):
                continue
            # Boxes sitting on the dark left section bar (e.g. "NEIGHBORHOOD").
            if _touches_dark_banner(processed, x, y, box_h):
                continue

            seen.add(dedupe_key)
            candidates.append((x, y, x + box_w, y + box_h, box_w, box_h, border_dark))

    clustered, median_width, median_height = _cluster_by_dominant_size(
        candidates, min_side, max_side
    )

    # X marks often break square contours; recover those via H/V line morphology.
    if median_width and median_height:
        clustered.extend(
            _recover_from_line_frames(
                processed,
                binaries[0],
                median_width,
                median_height,
                left_margin=left_margin,
            )
        )
        clustered = _non_max_suppression(clustered)
        clustered.extend(
            _complete_grid_gaps(
                processed,
                clustered,
                int(round(median_width)),
                int(round(median_height)),
                left_margin=left_margin,
            )
        )
        clustered = _non_max_suppression(clustered)
        # X strokes and watermarks can erase one or two sides of the printed
        # frame; those boxes never survive the contour/line filters above.
        clustered.extend(
            _recover_partial_frames(
                processed,
                boosted,
                binaries[0],
                clustered,
                int(round(median_width)),
                int(round(median_height)),
                left_margin=left_margin,
            )
        )

    merged = _non_max_suppression(clustered)

    boxes: list[Box] = []
    for x1, y1, x2, y2 in merged:
        is_checked = _is_checked(processed, x1, y1, x2, y2) or _is_faint_checked(
            processed, boosted, x1, y1, x2, y2
        )
        if scale_to_original != 1.0:
            x1 = int(round(x1 * scale_to_original))
            y1 = int(round(y1 * scale_to_original))
            x2 = int(round(x2 * scale_to_original))
            y2 = int(round(y2 * scale_to_original))
        boxes.append(Box(bbox=(x1, y1, x2, y2), is_checked=is_checked))

    return boxes


def _boost_midtones(gray: np.ndarray) -> np.ndarray:
    """Gamma-darken light-gray print so faint frames/marks pass darkness thresholds."""
    lut = (255.0 * (np.arange(256) / 255.0) ** FAINT_BOOST_GAMMA).astype(np.uint8)
    return cv2.LUT(gray, lut)


def _is_faint_checked(
    gray: np.ndarray, boosted: np.ndarray, x1: int, y1: int, x2: int, y2: int
) -> bool:
    """True for watermark-bleached X marks recovered via boosted fill + X pattern."""
    fill_boosted = _inner_fill_ratio(boosted, x1, y1, x2, y2)
    if not (CHECKED_FILL_THRESHOLD < fill_boosted <= 0.60):
        return False
    width = x2 - x1
    height = y2 - y1
    return (
        _x_pattern_score(boosted, x1, y1, width, height) >= 0.15
        and _x_pattern_score(gray, x1, y1, width, height) >= 0.10
    )


def _dark_fraction(values: np.ndarray, threshold: int) -> float:
    """Fraction of pixels darker than threshold (fast path for tiny slices)."""
    # count_nonzero avoids np.mean's per-call overhead; these tiny slices are
    # evaluated hundreds of thousands of times per page.
    return np.count_nonzero(values < threshold) / values.size


def _border_dark_ratio(gray: np.ndarray, x: int, y: int, width: int, height: int) -> float:
    """Dark-pixel fraction along the box perimeter (all four edges)."""
    peri_vals = np.concatenate(
        [
            gray[y, x : x + width],
            gray[y + height - 1, x : x + width],
            gray[y : y + height, x],
            gray[y : y + height, x + width - 1],
        ]
    )
    return _dark_fraction(peri_vals, 160)


def _side_dark_ratios(
    gray: np.ndarray, x: int, y: int, width: int, height: int
) -> list[float]:
    """Per-side dark ratios: top, bottom, left, right."""
    return [
        _dark_fraction(gray[y, x : x + width], 150),
        _dark_fraction(gray[y + height - 1, x : x + width], 150),
        _dark_fraction(gray[y : y + height, x], 150),
        _dark_fraction(gray[y : y + height, x + width - 1], 150),
    ]


def _cluster_by_dominant_size(
    candidates: list[tuple[int, int, int, int, int, int, float]],
    min_side: int,
    max_side: int,
) -> tuple[list[tuple[int, int, int, int]], float | None, float | None]:
    """Keep candidates near the dominant checkbox width/height; return that size."""
    if not candidates:
        return [], None, None

    strong = [c for c in candidates if c[6] >= CHECKBOX_STRONG_BORDER_THRESHOLD] or candidates
    widths = [c[4] for c in strong]
    hist, bins = np.histogram(widths, bins=np.arange(min_side, max_side + 2))
    peak = int(bins[int(np.argmax(hist))])
    near_peak = [c for c in strong if abs(c[4] - peak) <= 2]
    median_width = float(np.median([c[4] for c in near_peak])) if near_peak else float(peak)
    median_height = float(np.median([c[5] for c in near_peak])) if near_peak else median_width

    width_tol = max(2.0, CHECKBOX_SIZE_CLUSTER_WIDTH_TOL * median_width)
    max_height = median_height + max(1.0, CHECKBOX_SIZE_CLUSTER_HEIGHT_TOL_UP * median_height)
    min_height = median_height - max(2.0, CHECKBOX_SIZE_CLUSTER_HEIGHT_TOL_DOWN * median_height)

    clustered = [
        (x1, y1, x2, y2)
        for x1, y1, x2, y2, bw, bh, _ in candidates
        if abs(bw - median_width) <= width_tol and min_height <= bh <= max_height
    ]
    return clustered, median_width, median_height


def _recover_from_line_frames(
    gray: np.ndarray,
    binary: np.ndarray,
    median_width: float,
    median_height: float,
    left_margin: int = 0,
) -> list[tuple[int, int, int, int]]:
    """Recover frames broken by X marks via horizontal/vertical line morphology."""
    width = int(round(median_width))
    height = int(round(median_height))
    h_len = max(width - 2, 8)
    v_len = max(height - 2, 8)

    grid = cv2.bitwise_or(
        cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1)),
        ),
        cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len)),
        ),
    )
    grid = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    max_height_tight = median_height + max(
        1.0, CHECKBOX_SIZE_CLUSTER_HEIGHT_TOL_UP * median_height
    )
    min_height = median_height - max(
        2.0, CHECKBOX_SIZE_CLUSTER_HEIGHT_TOL_DOWN * median_height
    )
    max_height_raw = median_height + max(2.0, 0.22 * median_height)

    recovered: list[tuple[int, int, int, int]] = []
    contours, _ = cv2.findContours(grid, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, box_w, box_h = cv2.boundingRect(contour)
        if x < left_margin:
            continue
        if abs(box_w - median_width) > 3:
            continue
        if not (min_height <= box_h <= max_height_raw):
            continue

        variants: list[tuple[int, int, int, int]] = []
        if min_height <= box_h <= max_height_tight:
            variants.append((x, y, box_w, box_h))
        # Snap inflated X-boxes down to the dominant checkbox size.
        variants.append((x, y, width, height))

        best: tuple[float, tuple[int, int, int, int]] | None = None
        for vx, vy, vw, vh in variants:
            if vy < 0 or vx + vw >= gray.shape[1] or vy + vh >= gray.shape[0]:
                continue
            if not (CHECKBOX_ASPECT_RATIO_MIN <= vw / vh <= CHECKBOX_ASPECT_RATIO_MAX):
                continue

            sides = _side_dark_ratios(gray, vx, vy, vw, vh)
            mean_sides = float(np.mean(sides))
            if mean_sides < 0.35:
                continue
            if sum(side >= 0.4 for side in sides) < 3:
                continue
            # Clamped text glyphs (e.g. "Att.") typically lose the bottom side.
            if box_h > max_height_tight and min(sides) < 0.35:
                continue
            fill = _inner_fill_ratio(gray, vx, vy, vx + vw, vy + vh)
            if fill <= 0.18 and _is_baseline_only_ghost(sides):
                continue

            if best is None or mean_sides > best[0]:
                best = (mean_sides, (vx, vy, vx + vw, vy + vh))

        if best is not None and not _touches_dark_banner(gray, best[1][0], best[1][1], best[1][3] - best[1][1]):
            recovered.append(best[1])

    return recovered


def _best_frame(
    gray: np.ndarray, x: int, y: int, width: int, height: int, radius: int = 3
) -> tuple[float, list[float], int, int] | None:
    """Slide a small window to find the offset with the strongest four-sided frame."""
    best: tuple[float, list[float], int, int] | None = None
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            xx, yy = x + dx, y + dy
            if xx < 0 or yy < 0 or xx + width >= gray.shape[1] or yy + height >= gray.shape[0]:
                continue
            sides = _side_dark_ratios(gray, xx, yy, width, height)
            mean_sides = float(np.mean(sides))
            if best is None or mean_sides > best[0]:
                best = (mean_sides, sides, xx, yy)
    return best


def _frame_accepts(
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


def _is_baseline_only_ghost(sides: list[float]) -> bool:
    """Horizontal rule alone can look like an empty checkbox bottom edge."""
    top, bottom, left, right = sides
    return bottom >= 0.7 and top < 0.35 and left < 0.35 and right < 0.35


def _estimate_pitches(
    boxes: list[tuple[int, int, int, int]],
) -> tuple[list[int], list[int]]:
    """Estimate common horizontal and vertical spacings between neighboring boxes."""
    dxs: list[int] = []
    dys: list[int] = []
    for i, (ax1, ay1, _, _) in enumerate(boxes):
        for bx1, by1, _, _ in boxes[i + 1 :]:
            dx = abs(bx1 - ax1)
            dy = abs(by1 - ay1)
            if dy <= 4 and 35 <= dx <= 160:
                dxs.append(dx)
            if dx <= 4 and 12 <= dy <= 40:
                dys.append(dy)

    def _modes(values: list[int], bin_size: int, limit: int = 4) -> list[int]:
        """Most frequent binned pitches (min count 2)."""
        if not values:
            return []
        hist: dict[int, int] = {}
        for value in values:
            key = int(round(value / bin_size)) * bin_size
            hist[key] = hist.get(key, 0) + 1
        ranked = sorted(hist.items(), key=lambda item: (-item[1], item[0]))
        return [pitch for pitch, count in ranked[:limit] if count >= 2]

    pitches_x = _modes(dxs, 2)
    pitches_y = _modes(dys, 1)
    # A common 3-column layout leaves a ~2x gap when the middle box is missing.
    for pitch in list(pitches_x):
        half = pitch // 2
        if pitch >= 100 and half >= 35 and half not in pitches_x:
            pitches_x.append(half)
    return pitches_x, pitches_y


def _complete_grid_gaps(
    gray: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    median_width: int,
    median_height: int,
    left_margin: int = 0,
) -> list[tuple[int, int, int, int]]:
    """Fill missing checkboxes by probing regular row/column pitches."""
    if len(boxes) < 2:
        return []

    existing = list(boxes)
    added: list[tuple[int, int, int, int]] = []
    pitches_x, pitches_y = _estimate_pitches(existing)

    def _exists(candidate: tuple[int, int, int, int]) -> bool:
        """True if candidate overlaps an existing or newly added box."""
        return any(_iou(candidate, box) >= 0.3 for box in existing) or any(
            _iou(candidate, box) >= 0.3 for box in added
        )

    def _try_add(
        x: int,
        y: int,
        *,
        width: int | None = None,
        height: int | None = None,
        mode: str = "strict",
    ) -> bool:
        """Snap to best frame at (x, y) and append if it passes acceptance gates."""
        box_w = width if width is not None else median_width
        box_h = height if height is not None else median_height
        best = _best_frame(gray, x, y, box_w, box_h, radius=3)
        if best is None:
            return False
        mean_sides, sides, xx, yy = best
        if xx <= left_margin:
            return False
        candidate = (xx, yy, xx + box_w, yy + box_h)
        # Use fill bands (not the soft _is_checked cutoff) so noise-level ink
        # inside empty Rapid-like cells is not treated as a mark.
        fill = _inner_fill_ratio(gray, *candidate)
        if fill < 0.20:
            checked = False
        elif fill >= 0.30:
            checked = True
        else:
            return False
        accept_mode = mode
        if mode in {"loose", "checked_strong"} and not checked:
            return False
        if mode == "faint_empty" and checked:
            return False
        if not _frame_accepts(mean_sides, sides, mode=accept_mode):
            # Column empty slots may only retain top+left printed edges.
            if not (
                mode == "strict"
                and not checked
                and _frame_accepts(mean_sides, sides, mode="faint_empty")
            ):
                return False
        # Text glyphs / solid banners can mimic a square frame. Real X marks
        # sit in a mid fill band; empty boxes stay nearly white inside.
        if checked:
            # Words and watermark blobs are roughly uniform (xscore ~0); real
            # X marks concentrate ink on the diagonals.
            xscore = _x_pattern_score(gray, xx, yy, box_w, box_h)
            strong_mark = 0.50 <= fill <= 0.90 and sides[0] >= 0.35 and xscore >= 0.05
            faint_mark = (
                0.30 <= fill < 0.50
                and xscore >= 0.15
                and mean_sides >= 0.70
                and sum(side >= 0.4 for side in sides) >= 3
                and sides[0] >= 0.45
                and sides[1] >= 0.7
            )
            if not (strong_mark or faint_mark):
                return False
        else:
            # Keep below the checked-classification cutoff; a box added as
            # "empty" that would display as checked is a text artifact.
            if fill > CHECKED_FILL_THRESHOLD:
                return False
            if _is_baseline_only_ghost(sides):
                return False
            top, bottom, left, right = sides
            # Remnant empties keep top+left; reject bottom-led table corners.
            if bottom < 0.25 and not (top >= 0.7 and left >= 0.7):
                return False
            if top < 0.25 and not (
                (left >= 0.7 and right >= 0.7) or (bottom >= 0.7 and left >= 0.7 and right < 0.4)
            ):
                return False
        if _touches_dark_banner(gray, xx, yy, box_h):
            return False
        if _exists(candidate):
            return False
        added.append(candidate)
        return True

    for _ in range(3):
        grew = False
        pool = existing + added

        # Only fill clear mid-gap holes (~2x the local pitch). End extension is
        # reserved for the more constrained singleton / empty-row passes below.
        rows: dict[int, list[tuple[int, int, int, int]]] = {}
        for box in pool:
            rows.setdefault(int(round(box[1] / 3.0)) * 3, []).append(box)
        for row in rows.values():
            row = sorted(row, key=lambda box: box[0])
            if len(row) < 2:
                continue
            xs = [box[0] for box in row]
            small = [
                xs[i + 1] - xs[i]
                for i in range(len(xs) - 1)
                if 40 <= xs[i + 1] - xs[i] <= 100
            ]
            typical = float(np.median(small)) if small else None
            for i in range(len(xs) - 1):
                gap = xs[i + 1] - xs[i]
                if typical and 1.7 * typical <= gap <= 2.4 * typical:
                    grew = _try_add(xs[i] + gap // 2, row[i][1]) or grew
                    continue
                # Three-column rows often leave a ~2x hole when the middle is missed.
                half = gap // 2
                if 100 <= gap <= 200 and 40 <= half <= 100:
                    grew = _try_add(xs[i] + half, row[i][1]) or grew

        cols: dict[int, list[tuple[int, int, int, int]]] = {}
        for box in pool:
            cols.setdefault(int(round(box[0] / 3.0)) * 3, []).append(box)
        for col in cols.values():
            col = sorted(col, key=lambda box: box[1])
            if len(col) < 2:
                continue
            ys = [box[1] for box in col]
            small = [
                ys[i + 1] - ys[i]
                for i in range(len(ys) - 1)
                if 12 <= ys[i + 1] - ys[i] <= 36
            ]
            if not small:
                continue
            typical = float(np.median(small))
            for i in range(len(ys) - 1):
                gap = ys[i + 1] - ys[i]
                if 1.7 * typical <= gap <= 2.4 * typical:
                    grew = _try_add(col[i][0], ys[i] + gap // 2) or grew

        if not grew:
            break

    # Singleton rows: seed-sized x-pitches recover isolated pairs like Sale Yes/No.
    row_buckets: dict[int, list[tuple[int, int, int, int]]] = {}
    for box in existing:
        row_buckets.setdefault(int(round(box[1] / 3.0)) * 3, []).append(box)
    for row in row_buckets.values():
        if len(row) != 1:
            continue
        box = row[0]
        seed_w = box[2] - box[0]
        seed_h = box[3] - box[1]
        for pitch in pitches_x[:3]:
            _try_add(box[0] - pitch, box[1], width=seed_w, height=seed_h, mode="loose")
            _try_add(box[0] + pitch, box[1], width=seed_w, height=seed_h, mode="loose")

    # Page x-pitches beside empty boxes for checked recoveries only
    # (fill-gated): Zoning Legal left of empties, Sewer Other next to Public.
    for row in row_buckets.values():
        if not row:
            continue
        for box in row:
            if _is_checked(gray, *box):
                continue
            for pitch in pitches_x[:4]:
                _try_add(box[0] - pitch, box[1], mode="checked_strong")
                _try_add(box[0] + pitch, box[1], mode="checked_strong")

    # Column y-pitch probes recover watermarked utility rows and stacked
    # neighborhood choices (Property Values Stable above In Balance).
    # Only seed from boxes that already sit in a horizontal checkbox pair, so
    # isolated letter-like hits do not grow vertical FP chains.
    all_boxes = existing + added

    def _has_row_neighbor(box: tuple[int, int, int, int]) -> bool:
        """True if another box sits on the same row at a plausible horizontal pitch."""
        return any(
            other is not box
            and abs(other[1] - box[1]) <= 4
            and 35 <= abs(other[0] - box[0]) <= 160
            for other in all_boxes
        )

    col_buckets: dict[int, list[tuple[int, int, int, int]]] = {}
    for box in all_boxes:
        col_buckets.setdefault(int(round(box[0] / 3.0)) * 3, []).append(box)
    for col in col_buckets.values():
        col = sorted(col, key=lambda box: box[1])
        ys = [box[1] for box in col]
        local = [
            ys[i + 1] - ys[i]
            for i in range(len(ys) - 1)
            if 12 <= ys[i + 1] - ys[i] <= 36
        ]
        pitches = list(dict.fromkeys((local[:1] if local else []) + pitches_y[:2]))
        seeds = [
            box
            for box in (col if len(col) == 1 else [col[0], col[-1]])
            if _has_row_neighbor(box)
        ]
        for box in seeds:
            for pitch in pitches:
                _try_add(box[0], box[1] - pitch, mode="checked_strong")
                _try_add(box[0], box[1] + pitch, mode="checked_strong")
                # Empty end-of-column slots (Growth Rapid, Marketing Over 6).
                if len(col) >= 2:
                    _try_add(box[0], box[1] - pitch, mode="strict")
                    _try_add(box[0], box[1] + pitch, mode="strict")
                    _try_add(box[0], box[1] - pitch, mode="faint_empty")
                    _try_add(box[0], box[1] + pitch, mode="faint_empty")

    return added


def _x_pattern_score(gray: np.ndarray, x: int, y: int, width: int, height: int) -> float:
    """Score how X-like the interior is (diagonals/center dark, edge midpoints light)."""
    inset = 2
    roi = (gray[y + inset : y + height - inset, x + inset : x + width - inset] < 160).astype(float)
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


def _horizontally_isolated(
    gray: np.ndarray, x: int, y: int, width: int, height: int
) -> bool:
    """Whitespace on both sides; running text and table content fail this."""
    y1, y2 = y + height // 4, y + 3 * height // 4
    left = gray[y1:y2, max(0, x - 8) : max(0, x - 3)]
    right = gray[y1:y2, x + width + 3 : x + width + 8]
    left_dark = float(np.mean(left < 150)) if left.size else 1.0
    right_dark = float(np.mean(right < 150)) if right.size else 1.0
    return left_dark < 0.3 and right_dark < 0.3


def _recover_partial_frames(
    gray: np.ndarray,
    boosted: np.ndarray,
    binary: np.ndarray,
    existing: list[tuple[int, int, int, int]],
    median_width: int,
    median_height: int,
    *,
    left_margin: int,
) -> list[tuple[int, int, int, int]]:
    """Recover partially erased or faintly printed frames via hollow-square template match."""
    if len(existing) < 2:
        return []

    template = np.zeros((median_height, median_width), np.uint8)
    cv2.rectangle(template, (0, 0), (median_width - 1, median_height - 1), 255, 1)
    res = cv2.matchTemplate(binary, template, cv2.TM_CCOEFF_NORMED)
    # Local maxima only: one candidate per box-sized neighborhood.
    dilated = cv2.dilate(res, np.ones((median_height, median_width), np.uint8))
    ys, xs = np.where((res >= 0.20) & (res >= dilated - 1e-6))
    scores = res[ys, xs]

    # Spatial dedupe on a box-sized grid. Keep a second hit in the same cell
    # only when its score is within 0.05 of the best — enough for a real box
    # suppressed by a nearby text match (Zoning "Legal"), without flooding
    # the pass with weaker letter/X ghosts.
    cell_best: dict[tuple[int, int], list[tuple[float, int, int]]] = {}
    for score, x, y in zip(scores.tolist(), xs.tolist(), ys.tolist()):
        key = (x // median_width, y // median_height)
        entry = (float(score), int(x), int(y))
        bucket = cell_best.setdefault(key, [])
        bucket.append(entry)
        bucket.sort(reverse=True)
        del bucket[2:]
    for key, bucket in cell_best.items():
        if len(bucket) > 1 and bucket[0][0] - bucket[1][0] > 0.05:
            del bucket[1:]
    candidates = sorted(
        (entry for bucket in cell_best.values() for entry in bucket),
        reverse=True,
    )

    def has_partner(
        xx: int, yy: int, pool: list[tuple[int, int, int, int]]
    ) -> tuple[bool, bool]:
        """Whether a row and/or column neighbor exists in the pool."""
        row = col = False
        for bx, by, _, _ in pool:
            if abs(by - yy) <= 4 and 35 <= abs(bx - xx) <= 80:
                row = True
            if abs(bx - xx) <= 4 and 14 <= abs(by - yy) <= 40:
                col = True
        return row, col

    added: list[tuple[int, int, int, int]] = []
    added_checked: list[tuple[int, int, int, int]] = []

    faint_rejected: set[tuple[int, int]] = set()

    def try_faint_frame(x: int, y: int) -> bool:
        """Accept a light-gray frame visible only in the boosted channel, near a partner."""
        # Frames printed in light gray are invisible at the standard darkness
        # cutoff but form a complete square in the boosted channel.
        # Static-gate rejections cannot flip in later partner rounds.
        if (x, y) in faint_rejected:
            return False
        # Cheap pre-gate: all four perimeter bands (frame position +/- 2px)
        # must contain some dark ink before the sliding frame search runs.
        band = 2
        strips = (
            boosted[max(0, y - band) : y + band + 1, x : x + median_width],
            boosted[
                y + median_height - 1 - band : y + median_height + band,
                x : x + median_width,
            ],
            boosted[y : y + median_height, max(0, x - band) : x + band + 1],
            boosted[
                y : y + median_height,
                x + median_width - 1 - band : x + median_width + band,
            ],
        )
        if any(
            strip.size == 0 or float(np.mean(strip < 150)) < 0.12 for strip in strips
        ):
            faint_rejected.add((x, y))
            return False
        best = _best_frame(boosted, x, y, median_width, median_height, radius=2)
        if best is None:
            faint_rejected.add((x, y))
            return False
        mean_sides, sides, xx, yy = best
        if mean_sides < 0.85 or min(sides) < 0.60:
            faint_rejected.add((x, y))
            return False
        if xx <= left_margin:
            faint_rejected.add((x, y))
            return False
        candidate = (xx, yy, xx + median_width, yy + median_height)
        if any(_iou(candidate, b) >= 0.2 for b in existing + added):
            return False
        # Corroboration: faint frames are only trusted next to a detected box
        # on the same row/column; isolated hits are usually stray print.
        row_partner, col_partner = has_partner(xx, yy, existing + added)
        if not (row_partner or col_partner):
            return False
        if _touches_dark_banner(gray, xx, yy, median_height):
            return False
        if not _horizontally_isolated(gray, xx, yy, median_width, median_height):
            return False
        # Light-gray header text is invisible to the plain isolation check but
        # forms letter-shaped pseudo-frames in the boosted channel. Words crowd
        # both flanks; a real checkbox keeps at least one open flank even when
        # its label sits close on the other side.
        band_y1 = yy + median_height // 4
        band_y2 = yy + 3 * median_height // 4
        left_strip = boosted[band_y1:band_y2, max(0, xx - 8) : max(0, xx - 3)]
        right_strip = boosted[
            band_y1:band_y2, xx + median_width + 3 : xx + median_width + 8
        ]
        left_dark = float(np.mean(left_strip < 150)) if left_strip.size else 1.0
        right_dark = float(np.mean(right_strip < 150)) if right_strip.size else 1.0
        if min(left_dark, right_dark) >= 0.3:
            return False
        # Gray-shaded table cells saturate inside; real faint boxes stay light.
        if _inner_fill_ratio(boosted, *candidate) > 0.60:
            return False
        added.append(candidate)
        return True

    def evaluate(x: int, y: int, *, allow_partner: bool) -> bool:
        """Validate a template hit as a checkbox; optionally require a neighbor."""
        # Cheap pre-gate before the sliding frame search.
        quick_fill = _inner_fill_ratio(gray, x, y, x + median_width, y + median_height)
        if quick_fill > 0.92:
            return False
        if try_faint_frame(x, y):
            return True
        best = _best_frame(gray, x, y, median_width, median_height, radius=2)
        if best is None:
            return False
        mean_sides, sides, xx, yy = best
        if mean_sides < 0.35:
            return False
        if xx <= left_margin:
            return False
        candidate = (xx, yy, xx + median_width, yy + median_height)
        if any(_iou(candidate, b) >= 0.2 for b in existing + added):
            return False
        if _touches_dark_banner(gray, xx, yy, median_height):
            return False
        if not _horizontally_isolated(gray, xx, yy, median_width, median_height):
            return False
        fill = _inner_fill_ratio(gray, *candidate)
        xscore = _x_pattern_score(gray, xx, yy, median_width, median_height)
        # Frame-maximizing snap can land on a table rule and destroy the X
        # pattern (Zoning Legal). Re-seat toward the best local X when the
        # interior is clearly marked but the pattern score collapsed.
        if fill >= 0.40 and xscore < 0.15:
            best_xs = xscore
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    sx, sy = xx + dx, yy + dy
                    if (
                        sx <= left_margin
                        or sy < 0
                        or sx + median_width >= gray.shape[1]
                        or sy + median_height >= gray.shape[0]
                    ):
                        continue
                    xs2 = _x_pattern_score(gray, sx, sy, median_width, median_height)
                    if xs2 <= best_xs:
                        continue
                    sides2 = _side_dark_ratios(gray, sx, sy, median_width, median_height)
                    mean2 = float(np.mean(sides2))
                    if mean2 < 0.35:
                        continue
                    fill2 = _inner_fill_ratio(
                        gray, sx, sy, sx + median_width, sy + median_height
                    )
                    if fill2 < 0.35:
                        continue
                    if any(
                        _iou((sx, sy, sx + median_width, sy + median_height), b) >= 0.2
                        for b in existing + added
                    ):
                        continue
                    best_xs = xs2
                    mean_sides, sides, xx, yy, fill, xscore = (
                        mean2,
                        sides2,
                        sx,
                        sy,
                        fill2,
                        xs2,
                    )
                    candidate = (xx, yy, xx + median_width, yy + median_height)
        top, bottom, left, right = sides
        # Solid banner squares (white-on-black section labels) mimic X boxes.
        full_dark = float(
            np.mean(gray[yy : yy + median_height, xx : xx + median_width] < 140)
        )

        # Standalone: an X-filled box keeping one full vertical side.
        checked_strong = (
            0.45 <= fill <= 0.90
            and full_dark < 0.65
            and mean_sides >= 0.55
            and sum(side >= 0.85 for side in sides) >= 2
            and max(left, right) >= 0.9
            and xscore >= 0.10
        )
        if checked_strong:
            added.append(candidate)
            added_checked.append(candidate)
            return True
        if not allow_partner:
            return False

        row_partner, col_partner = has_partner(xx, yy, existing)
        # Faint printed X (watermark/noise) next to detected boxes. Floors keep
        # out handwriting ("Propane") and bare dimension "X" glyphs that sit on
        # a table rule with only ~0.15 fill and a missing side.
        partner_checked_faint = (
            (row_partner or col_partner)
            and 0.22 <= fill <= 0.45
            and top >= 0.9
            and min(sides) >= 0.30
            and mean_sides >= 0.45
            and xscore >= 0.18
        )
        # Bold X that tore the printed frame (Street Private). Needs a
        # neighbor on the same row/column. xscore floor is high enough to
        # reject diagonal watermark strokes sitting on a table rule
        # (Water-label FP scored ~0.15) while real X marks stay ≥0.25.
        partner_checked_broken = (
            (row_partner or col_partner)
            and 0.40 <= fill <= 0.90
            and full_dark < 0.70
            and mean_sides >= 0.35
            and sum(side >= 0.35 for side in sides) >= 2
            and xscore >= 0.22
            # Watermark/text on a baseline: strong bottom rule, missing top.
            and not (top < 0.35 and bottom >= 0.90)
        )
        if partner_checked_faint or partner_checked_broken:
            added.append(candidate)
            added_checked.append(candidate)
            return True
        # Empty box with a near-complete frame beside a detected box; table
        # corners keep the top ruling but lose the printed bottom edge.
        empty_full_frame = (
            row_partner
            and fill <= 0.10
            and top >= 0.9
            and bottom >= 0.9
            and max(left, right) >= 0.9
        )
        # Empty companion of a checked box recovered in this pass (Yes/No
        # pairs); anchoring on pass-recovered boxes only avoids chain growth.
        # Require three decent sides so table-rule corners and page-border
        # ghosts beside a new checked box (Street Private gutters) stay out.
        companion_row, _ = has_partner(xx, yy, added_checked)
        partner_empty = (
            companion_row
            and fill <= 0.15
            and (top >= 0.9 or bottom >= 0.9)
            and sum(side >= 0.5 for side in sides) >= 3
            and mean_sides >= 0.45
        )
        if empty_full_frame or partner_empty:
            added.append(candidate)
            return True
        return False

    deferred: list[tuple[int, int]] = []
    for score, x, y in candidates:
        if score >= 0.28:
            if not evaluate(x, y, allow_partner=False):
                deferred.append((x, y))
        else:
            deferred.append((x, y))

    def near_partner(x: int, y: int) -> bool:
        """True if a row or column neighbor already exists among known boxes."""
        row, col = has_partner(x, y, existing + added)
        return row or col

    # Partner rules run after standalone adds so pairs can anchor each other.
    for _ in range(2):
        progressed = False
        remaining = []
        for x, y in deferred:
            if not near_partner(x, y):
                remaining.append((x, y))
                continue
            if evaluate(x, y, allow_partner=True):
                progressed = True
            else:
                remaining.append((x, y))
        deferred = remaining
        if not progressed:
            break

    return added


def _touches_dark_banner(gray: np.ndarray, x: int, y: int, height: int) -> bool:
    """True when the box sits on a dark vertical section label bar."""
    if x <= 1:
        return True
    strip = gray[y : y + height, max(0, x - 8) : x]
    if strip.size == 0:
        return False
    # Banner edge + antialias often sits near ~110–130 gray.
    return float(np.mean(strip)) < 140.0


def _inner_fill_ratio(processed: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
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
    return _dark_fraction(roi, CHECKED_PIXEL_THRESHOLD)


def _is_checked(processed: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> bool:
    """True when inner dark fill exceeds the checked threshold."""
    return _inner_fill_ratio(processed, x1, y1, x2, y2) > CHECKED_FILL_THRESHOLD


def _iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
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


def _non_max_suppression(
    boxes: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Drop overlapping boxes, keeping larger ones first."""
    if not boxes:
        return []

    boxes = sorted(boxes, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]), reverse=True)
    kept: list[tuple[int, int, int, int]] = []

    for box in boxes:
        if all(_iou(box, kept_box) < NMS_IOU_THRESHOLD for kept_box in kept):
            kept.append(box)

    return kept
