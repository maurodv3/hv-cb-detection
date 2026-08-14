import asyncio
from io import BytesIO

import cv2
import numpy as np
import pytest
from fastapi import HTTPException
from starlette.datastructures import Headers, UploadFile

from services.validation import load_and_maybe_downscale, validate_upload


def _encode(ext: str, size: int = 250) -> bytes:
    image = np.full((size, size, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(ext, image)
    assert ok
    return buf.tobytes()


def _upload(
    data: bytes,
    content_type: str | None,
    filename: str = "upload.bin",
) -> UploadFile:
    headers = Headers({"content-type": content_type} if content_type else {})
    return UploadFile(file=BytesIO(data), filename=filename, headers=headers)


def _validate(
    data: bytes, content_type: str | None, filename: str = "upload.bin"
) -> bytes:
    return asyncio.run(validate_upload(_upload(data, content_type, filename)))


@pytest.mark.parametrize(
    "ext,content_type,filename",
    [
        (".png", "image/png", "form.png"),
        (".jpg", "image/jpeg", "form.jpg"),
        (".jpg", "image/jpg", "form.jpg"),
        (".jpeg", "image/jpeg", "form.jpeg"),
        (".jpg", None, "form.jpg"),
    ],
)
def test_validate_upload_accepts_png_and_jpeg(ext, content_type, filename):
    data = _encode(ext)
    assert _validate(data, content_type, filename) == data


def test_validate_upload_rejects_unsupported_content_type():
    data = _encode(".jpg")
    with pytest.raises(HTTPException) as exc:
        _validate(data, "image/gif", "form.gif")
    assert exc.value.status_code == 415
    assert "PNG and JPEG" in exc.value.detail


def test_validate_upload_rejects_invalid_magic():
    with pytest.raises(HTTPException) as exc:
        _validate(b"not-an-image", "image/jpeg", "form.jpg")
    assert exc.value.status_code == 415
    assert "Invalid" in exc.value.detail


def test_load_and_maybe_downscale_decodes_jpeg():
    image, scale = load_and_maybe_downscale(_encode(".jpg"))
    assert image is not None
    assert image.shape[0] == 250
    assert image.shape[1] == 250
    assert scale == 1.0
