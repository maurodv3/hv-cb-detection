from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from config import DEBUG_OUTPUT_DIR
from schemas.checkbox import Box


def save_debug_image(
    processed: np.ndarray,
    boxes: list[Box],
    scale_to_original: float,
    original_filename: str | None,
) -> Path:
    output_dir = Path(DEBUG_OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    if len(processed.shape) == 2:
        annotated = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
    else:
        annotated = processed.copy()

    for box in boxes:
        x1, y1, x2, y2 = box.bbox
        if scale_to_original != 1.0:
            x1 = int(round(x1 / scale_to_original))
            y1 = int(round(y1 / scale_to_original))
            x2 = int(round(x2 / scale_to_original))
            y2 = int(round(y2 / scale_to_original))

        color = (0, 255, 0) if box.is_checked else (0, 0, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 1)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = Path(original_filename or "upload.png").name
    output_path = output_dir / f"{timestamp}_{safe_name}"
    cv2.imwrite(str(output_path), annotated)
    return output_path
