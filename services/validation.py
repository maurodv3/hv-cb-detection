import cv2
import numpy as np
from fastapi import HTTPException, UploadFile

from config import MAX_PROCESSING_DIMENSION, MAX_UPLOAD_BYTES, MIN_IMAGE_DIMENSION

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


async def validate_upload(file: UploadFile) -> bytes:
    if file.content_type and file.content_type != "image/png":
        raise HTTPException(status_code=415, detail="Only PNG images are supported")

    contents = await file.read()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
        )
    if len(contents) < len(PNG_MAGIC) or contents[: len(PNG_MAGIC)] != PNG_MAGIC:
        raise HTTPException(status_code=415, detail="Invalid PNG file")

    return contents


def load_and_maybe_downscale(image_bytes: bytes) -> tuple[np.ndarray, float]:
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=422, detail="Unable to decode PNG image")

    height, width = image.shape[:2]
    if height < MIN_IMAGE_DIMENSION or width < MIN_IMAGE_DIMENSION:
        raise HTTPException(
            status_code=422,
            detail=f"Image must be at least {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION} pixels",
        )

    scale_to_original = 1.0
    max_dimension = max(height, width)
    if max_dimension > MAX_PROCESSING_DIMENSION:
        ratio = MAX_PROCESSING_DIMENSION / max_dimension
        new_width = int(width * ratio)
        new_height = int(height * ratio)
        image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        scale_to_original = width / new_width

    return image, scale_to_original
