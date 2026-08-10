import os

from fastapi import FastAPI, File, UploadFile

from config import is_debug_allowed
from schemas.checkbox import DetectResponse
from services.checkbox_detection import detect_checkboxes
from services.debug import save_debug_image
from services.preprocessing import preprocess
from services.validation import load_and_maybe_downscale, validate_upload

app = FastAPI()


@app.get("/status")
def status():
    return {"status": "ok"}


@app.post("/detect", response_model=DetectResponse)
async def detect(
    file: UploadFile = File(...),
    debug: bool = False,
):
    image_bytes = await validate_upload(file)
    image, scale_to_original = load_and_maybe_downscale(image_bytes)
    processed, _ = preprocess(image)
    boxes = detect_checkboxes(processed, scale_to_original)
    if debug and is_debug_allowed():
        save_debug_image(processed, boxes, scale_to_original, file.filename)
    return DetectResponse(boxes=boxes)


if __name__ == "__main__":
    import uvicorn

    os.environ.setdefault("ALLOW_DEBUG", "true")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
