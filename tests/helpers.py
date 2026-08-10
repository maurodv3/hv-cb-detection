import cv2
import numpy as np


def draw_empty_box(gray: np.ndarray, x: int, y: int, size: int = 20) -> np.ndarray:
    """Draw a hollow dark square checkbox frame."""
    out = gray.copy()
    cv2.rectangle(out, (x, y), (x + size - 1, y + size - 1), 0, 1)
    return out


def draw_filled_box(gray: np.ndarray, x: int, y: int, size: int = 20) -> np.ndarray:
    """Draw a hollow frame with a solid dark interior (checked)."""
    out = draw_empty_box(gray, x, y, size)
    inset = max(2, size // 4)
    out[y + inset : y + size - inset, x + inset : x + size - inset] = 0
    return out


def draw_x_mark(gray: np.ndarray, x: int, y: int, size: int = 24) -> np.ndarray:
    """Draw a hollow frame with diagonal X strokes."""
    out = draw_empty_box(gray, x, y, size)
    inset = 3
    cv2.line(
        out,
        (x + inset, y + inset),
        (x + size - 1 - inset, y + size - 1 - inset),
        0,
        1,
    )
    cv2.line(
        out,
        (x + size - 1 - inset, y + inset),
        (x + inset, y + size - 1 - inset),
        0,
        1,
    )
    return out
