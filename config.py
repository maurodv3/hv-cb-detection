import os

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MIN_IMAGE_DIMENSION = 200
MAX_PROCESSING_DIMENSION = 4096
DEBUG_OUTPUT_DIR = "debug_output"


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def is_debug_allowed() -> bool:
    """Debug image dumps are local-only (ALLOW_DEBUG=true). Off in Docker/deployed."""
    return _env_flag("ALLOW_DEBUG", default=False)


DESKEW_MIN_ANGLE_DEG = 0.5
PERSPECTIVE_MIN_AREA_RATIO = 0.3
# Skip warp when the detected page quad is already nearly axis-aligned.
PERSPECTIVE_MAX_CORNER_SHIFT_RATIO = 0.02

# Checkbox size as a fraction of image width (forms vary by DPI/crop).
CHECKBOX_MIN_SIDE_RATIO = 0.010
CHECKBOX_MAX_SIDE_RATIO = 0.030
CHECKBOX_MIN_SIDE_PX = 11
CHECKBOX_ASPECT_RATIO_MIN = 0.75
CHECKBOX_ASPECT_RATIO_MAX = 1.35
CHECKBOX_MIN_EXTENT = 0.45
CHECKBOX_BORDER_DARK_THRESHOLD = 0.35
CHECKBOX_STRONG_BORDER_THRESHOLD = 0.55
CHECKBOX_MAX_INTERIOR_FILL = 0.90
CHECKBOX_SIZE_CLUSTER_WIDTH_TOL = 0.15
# Height band is asymmetric: text FPs like "Att." run taller than real boxes,
# while some true checkboxes are slightly shorter.
CHECKBOX_SIZE_CLUSTER_HEIGHT_TOL_UP = 0.08
CHECKBOX_SIZE_CLUSTER_HEIGHT_TOL_DOWN = 0.18
# Faint handwritten marks can sit above 128; use a softer ink cutoff.
CHECKED_PIXEL_THRESHOLD = 180
# Keep above empty-cell noise (~0.12–0.13) but below faint real marks (~0.16+).
CHECKED_FILL_THRESHOLD = 0.15
CHECKBOX_INNER_INSET_RATIO = 0.25
NMS_IOU_THRESHOLD = 0.3
# Ignore tiny glyph-like hits on the left vertical section banner.
CHECKBOX_LEFT_MARGIN_RATIO = 0.05
# Gamma for the faint-structure channel: darkens light-gray print (faint box
# frames, watermark-bleached marks) below detection thresholds while leaving
# white background and solid ink unchanged.
FAINT_BOOST_GAMMA = 2.2
