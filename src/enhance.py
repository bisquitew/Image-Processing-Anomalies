from __future__ import annotations

import numpy as np


def enhance_image(
    image: np.ndarray,
    method: str = "clahe",
    enabled: bool = True,
) -> np.ndarray:
    """Temporary stub for Member 1's enhancement module.

    Returns a copy of the input BGR uint8 image until Member 1 implements
    denoising + (clahe | gamma | retinex) enhancement.
    """
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if not enabled:
        return image.copy()

    _ = method.lower()
    return image.copy()