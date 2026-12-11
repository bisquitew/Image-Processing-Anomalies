from __future__ import annotations

from typing import Any
import numpy as np


def detect_lights(image: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Temporary stub for Member 1's light/glare anomaly detector."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    h, w = image.shape[:2]
    empty_mask = np.zeros((h, w), dtype=np.uint8)
    return empty_mask, []