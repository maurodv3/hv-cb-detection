import cv2
import numpy as np

from config import (
    CHECKBOX_ASPECT_RATIO_MAX,
    CHECKBOX_ASPECT_RATIO_MIN,
    CHECKBOX_SIZE_CLUSTER_HEIGHT_TOL_DOWN,
    CHECKBOX_SIZE_CLUSTER_HEIGHT_TOL_UP,
    CHECKED_FILL_THRESHOLD,
)
from services.checkbox_detection.geometry import (
    is_baseline_only_ghost,
    iou,
    side_dark_ratios,
    touches_dark_banner,
)
from services.checkbox_detection.scoring import (
    best_frame,
    frame_accepts,
    horizontally_isolated,
    inner_fill_ratio,
    is_checked,
    x_pattern_score,
)


def recover_from_line_frames(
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

            sides = side_dark_ratios(gray, vx, vy, vw, vh)
            mean_sides = float(np.mean(sides))
            if mean_sides < 0.35:
                continue
            if sum(side >= 0.4 for side in sides) < 3:
                continue
            # Clamped text glyphs (e.g. "Att.") typically lose the bottom side.
            if box_h > max_height_tight and min(sides) < 0.35:
                continue
            fill = inner_fill_ratio(gray, vx, vy, vx + vw, vy + vh)
            if fill <= 0.18 and is_baseline_only_ghost(sides):
                continue

            if best is None or mean_sides > best[0]:
                best = (mean_sides, (vx, vy, vx + vw, vy + vh))

        if best is not None and not touches_dark_banner(
            gray, best[1][0], best[1][1], best[1][3] - best[1][1]
        ):
            recovered.append(best[1])

    return recovered


def estimate_pitches(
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

    def modes(values: list[int], bin_size: int, limit: int = 4) -> list[int]:
        """Most frequent binned pitches (min count 2)."""
        if not values:
            return []
        hist: dict[int, int] = {}
        for value in values:
            key = int(round(value / bin_size)) * bin_size
            hist[key] = hist.get(key, 0) + 1
        ranked = sorted(hist.items(), key=lambda item: (-item[1], item[0]))
        return [pitch for pitch, count in ranked[:limit] if count >= 2]

    pitches_x = modes(dxs, 2)
    pitches_y = modes(dys, 1)
    # A common 3-column layout leaves a ~2x gap when the middle box is missing.
    for pitch in list(pitches_x):
        half = pitch // 2
        if pitch >= 100 and half >= 35 and half not in pitches_x:
            pitches_x.append(half)
    return pitches_x, pitches_y


def complete_grid_gaps(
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
    pitches_x, pitches_y = estimate_pitches(existing)

    def exists(candidate: tuple[int, int, int, int]) -> bool:
        """True if candidate overlaps an existing or newly added box."""
        return any(iou(candidate, box) >= 0.3 for box in existing) or any(
            iou(candidate, box) >= 0.3 for box in added
        )

    def try_add(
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
        best = best_frame(gray, x, y, box_w, box_h, radius=3)
        if best is None:
            return False
        mean_sides, sides, xx, yy = best
        if xx <= left_margin:
            return False
        candidate = (xx, yy, xx + box_w, yy + box_h)
        # Use fill bands (not the soft is_checked cutoff) so noise-level ink
        # inside empty Rapid-like cells is not treated as a mark.
        fill = inner_fill_ratio(gray, *candidate)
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
        if not frame_accepts(mean_sides, sides, mode=accept_mode):
            # Column empty slots may only retain top+left printed edges.
            if not (
                mode == "strict"
                and not checked
                and frame_accepts(mean_sides, sides, mode="faint_empty")
            ):
                return False
        # Text glyphs / solid banners can mimic a square frame. Real X marks
        # sit in a mid fill band; empty boxes stay nearly white inside.
        if checked:
            # Words and watermark blobs are roughly uniform (xscore ~0); real
            # X marks concentrate ink on the diagonals.
            xscore = x_pattern_score(gray, xx, yy, box_w, box_h)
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
            if is_baseline_only_ghost(sides):
                return False
            top, bottom, left, right = sides
            # Remnant empties keep top+left; reject bottom-led table corners.
            if bottom < 0.25 and not (top >= 0.7 and left >= 0.7):
                return False
            if top < 0.25 and not (
                (left >= 0.7 and right >= 0.7) or (bottom >= 0.7 and left >= 0.7 and right < 0.4)
            ):
                return False
        if touches_dark_banner(gray, xx, yy, box_h):
            return False
        if exists(candidate):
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
                    grew = try_add(xs[i] + gap // 2, row[i][1]) or grew
                    continue
                # Three-column rows often leave a ~2x hole when the middle is missed.
                half = gap // 2
                if 100 <= gap <= 200 and 40 <= half <= 100:
                    grew = try_add(xs[i] + half, row[i][1]) or grew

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
                    grew = try_add(col[i][0], ys[i] + gap // 2) or grew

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
            try_add(box[0] - pitch, box[1], width=seed_w, height=seed_h, mode="loose")
            try_add(box[0] + pitch, box[1], width=seed_w, height=seed_h, mode="loose")

    # Page x-pitches beside empty boxes for checked recoveries only
    # (fill-gated): Zoning Legal left of empties, Sewer Other next to Public.
    for row in row_buckets.values():
        if not row:
            continue
        for box in row:
            if is_checked(gray, *box):
                continue
            for pitch in pitches_x[:4]:
                try_add(box[0] - pitch, box[1], mode="checked_strong")
                try_add(box[0] + pitch, box[1], mode="checked_strong")

    # Column y-pitch probes recover watermarked utility rows and stacked
    # neighborhood choices (Property Values Stable above In Balance).
    # Only seed from boxes that already sit in a horizontal checkbox pair, so
    # isolated letter-like hits do not grow vertical FP chains.
    all_boxes = existing + added

    def has_row_neighbor(box: tuple[int, int, int, int]) -> bool:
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
            if has_row_neighbor(box)
        ]
        for box in seeds:
            for pitch in pitches:
                try_add(box[0], box[1] - pitch, mode="checked_strong")
                try_add(box[0], box[1] + pitch, mode="checked_strong")
                # Empty end-of-column slots (Growth Rapid, Marketing Over 6).
                if len(col) >= 2:
                    try_add(box[0], box[1] - pitch, mode="strict")
                    try_add(box[0], box[1] + pitch, mode="strict")
                    try_add(box[0], box[1] - pitch, mode="faint_empty")
                    try_add(box[0], box[1] + pitch, mode="faint_empty")

    return added


def recover_partial_frames(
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
        best = best_frame(boosted, x, y, median_width, median_height, radius=2)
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
        if any(iou(candidate, b) >= 0.2 for b in existing + added):
            return False
        # Corroboration: faint frames are only trusted next to a detected box
        # on the same row/column; isolated hits are usually stray print.
        row_partner, col_partner = has_partner(xx, yy, existing + added)
        if not (row_partner or col_partner):
            return False
        if touches_dark_banner(gray, xx, yy, median_height):
            return False
        if not horizontally_isolated(gray, xx, yy, median_width, median_height):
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
        if inner_fill_ratio(boosted, *candidate) > 0.60:
            return False
        added.append(candidate)
        return True

    def evaluate(x: int, y: int, *, allow_partner: bool) -> bool:
        """Validate a template hit as a checkbox; optionally require a neighbor."""
        # Cheap pre-gate before the sliding frame search.
        quick_fill = inner_fill_ratio(gray, x, y, x + median_width, y + median_height)
        if quick_fill > 0.92:
            return False
        if try_faint_frame(x, y):
            return True
        best = best_frame(gray, x, y, median_width, median_height, radius=2)
        if best is None:
            return False
        mean_sides, sides, xx, yy = best
        if mean_sides < 0.35:
            return False
        if xx <= left_margin:
            return False
        candidate = (xx, yy, xx + median_width, yy + median_height)
        if any(iou(candidate, b) >= 0.2 for b in existing + added):
            return False
        if touches_dark_banner(gray, xx, yy, median_height):
            return False
        if not horizontally_isolated(gray, xx, yy, median_width, median_height):
            return False
        fill = inner_fill_ratio(gray, *candidate)
        xscore = x_pattern_score(gray, xx, yy, median_width, median_height)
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
                    xs2 = x_pattern_score(gray, sx, sy, median_width, median_height)
                    if xs2 <= best_xs:
                        continue
                    sides2 = side_dark_ratios(gray, sx, sy, median_width, median_height)
                    mean2 = float(np.mean(sides2))
                    if mean2 < 0.35:
                        continue
                    fill2 = inner_fill_ratio(
                        gray, sx, sy, sx + median_width, sy + median_height
                    )
                    if fill2 < 0.35:
                        continue
                    if any(
                        iou((sx, sy, sx + median_width, sy + median_height), b) >= 0.2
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
