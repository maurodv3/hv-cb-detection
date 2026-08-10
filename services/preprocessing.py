from dataclasses import dataclass

import cv2
import numpy as np

from config import (
    DESKEW_MIN_ANGLE_DEG,
    PERSPECTIVE_MAX_CORNER_SHIFT_RATIO,
    PERSPECTIVE_MIN_AREA_RATIO,
)


@dataclass
class PreprocessMetadata:
    deskew_angle_deg: float
    perspective_corrected: bool


def preprocess(image: np.ndarray) -> tuple[np.ndarray, PreprocessMetadata]:
    """Run the full preprocessing pipeline: gray, denoise, flatten, deskew, perspective."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    flattened = _flatten_background(denoised)
    deskewed, deskew_angle = _deskew(flattened)
    corrected, perspective_corrected = _correct_perspective(deskewed)

    metadata = PreprocessMetadata(
        deskew_angle_deg=deskew_angle,
        perspective_corrected=perspective_corrected,
    )
    return corrected, metadata


def _flatten_background(gray: np.ndarray) -> np.ndarray:
    """Normalize uneven lighting by dividing out a morphological background estimate."""
    background = cv2.morphologyEx(
        gray,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (35, 35)),
    )
    return cv2.divide(gray, background, scale=255)


def _deskew(gray: np.ndarray) -> tuple[np.ndarray, float]:
    """Estimate page tilt from Hough lines and rotate to make text horizontal."""
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=max(gray.shape[1] // 10, 100),
        maxLineGap=10,
    )
    if lines is None:
        return gray, 0.0

    angles: list[float] = []
    for line in lines:
        x1, y1, x2, y2 = line.reshape(-1)
        if abs(x2 - x1) < 1e-6:
            continue
        angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if abs(angle) < 45:
            angles.append(angle)

    if not angles:
        return gray, 0.0

    median_angle = float(np.median(angles))
    if abs(median_angle) < DESKEW_MIN_ANGLE_DEG:
        return gray, median_angle

    height, width = gray.shape[:2]
    center = (width // 2, height // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    rotated = cv2.warpAffine(
        gray,
        rotation_matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, median_angle


def _order_points(points: np.ndarray) -> np.ndarray:
    """Order four corner points as top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).reshape(-1)

    rect[0] = points[np.argmin(sums)]
    rect[2] = points[np.argmax(sums)]
    rect[1] = points[np.argmin(diffs)]
    rect[3] = points[np.argmax(diffs)]
    return rect


def _correct_perspective(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    """Warp a skewed page quad to a rectangle when corners deviate enough."""
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return gray, False

    height, width = gray.shape[:2]
    image_area = height * width
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for contour in contours[:5]:
        area = cv2.contourArea(contour)
        if area < PERSPECTIVE_MIN_AREA_RATIO * image_area:
            continue

        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) != 4:
            continue

        points = _order_points(approx.reshape(4, 2).astype(np.float32))
        destination = np.array(
            [
                [0, 0],
                [width - 1, 0],
                [width - 1, height - 1],
                [0, height - 1],
            ],
            dtype=np.float32,
        )

        # Flat scans are already rectangular; warping them only shifts boxes.
        max_shift = max(width, height) * PERSPECTIVE_MAX_CORNER_SHIFT_RATIO
        if np.max(np.abs(points - destination)) <= max_shift:
            return gray, False

        transform = cv2.getPerspectiveTransform(points, destination)
        warped = cv2.warpPerspective(gray, transform, (width, height))
        return warped, True

    return gray, False
