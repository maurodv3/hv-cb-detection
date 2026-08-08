from pydantic import BaseModel


class Box(BaseModel):
    bbox: tuple[int, int, int, int]
    is_checked: bool


class DetectResponse(BaseModel):
    boxes: list[Box]
