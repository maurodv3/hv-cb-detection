from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_IMAGES_DIR = REPO_ROOT / "test_images"
GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


@pytest.fixture
def white_gray() -> np.ndarray:
    """Small white grayscale canvas."""
    return np.full((64, 64), 255, dtype=np.uint8)
