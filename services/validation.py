import cv2
import numpy as np
from fastapi import HTTPException, UploadFile

from config import MAX_PROCESSING_DIMENSION, MAX_UPLOAD_BYTES, MIN_IMAGE_DIMENSION

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"
ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/jpg"}


def _is_supported_image(contents: bytes) -> bool:
    return contents.startswith(PNG_MAGIC) or contents.startswith(JPEG_MAGIC)


async def validate_upload(file: UploadFile) -> bytes:
    if file.content_type and file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415, detail="Only PNG and JPEG images are supported"
        )

    contents = await file.read()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB",
        )
    if not _is_supported_image(contents):
        raise HTTPException(status_code=415, detail="Invalid PNG or JPEG file")

    return contents


def load_and_maybe_downscale(image_bytes: bytes) -> tuple[np.ndarray, float]:
    buffer = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=422, detail="Unable to decode image")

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
