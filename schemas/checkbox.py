from pydantic import BaseModel, Field


class Box(BaseModel):
    bbox: tuple[int, int, int, int]
    is_checked: bool
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class DetectResponse(BaseModel):
    boxes: list[Box]
