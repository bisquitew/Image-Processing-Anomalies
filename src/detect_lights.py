"""Detection of unexpected bright spots, glare, and localized light anomalies."""

import cv2
import numpy as np


def _extract_boxes(mask: np.ndarray, min_area: int) -> list[tuple[int, int, int, int]]:
    """Extract bounding boxes from binary connected components above min_area."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            x, y, w, h = cv2.boundingRect(cnt)
            boxes.append((x, y, w, h))
    return boxes


def detect_light_anomalies(
    image: np.ndarray,
    v_thresh: int = 215,
    top_hat_thresh: int = 45,
    top_hat_ksize: int = 31,
    min_area: int = 35,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Identify localized light sources or glare using luminance + morphological top-hat filtering."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]

    # Top-hat highlights small/medium bright regions relative to dark surroundings
    kernel_size = top_hat_ksize if top_hat_ksize % 2 == 1 else top_hat_ksize + 1
    top_hat_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    top_hat = cv2.morphologyEx(v_channel, cv2.MORPH_TOPHAT, top_hat_kernel)

    _, bright_mask = cv2.threshold(v_channel, v_thresh, 255, cv2.THRESH_BINARY)
    _, local_peak_mask = cv2.threshold(top_hat, top_hat_thresh, 255, cv2.THRESH_BINARY)
    combined = cv2.bitwise_or(bright_mask, local_peak_mask)

    clean_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, clean_kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, clean_kernel)

    boxes = _extract_boxes(cleaned, min_area=min_area)
    return cleaned, boxes
