"""Detection of shadow anomalies using local illumination ratios."""

import cv2
import numpy as np


def detect_shadow_anomalies(
    image: np.ndarray,
    bg_sigma: float = 45.0,
    drop_ratio_thresh: float = 0.35,
    min_area: int = 200,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Segment abnormal shadow regions where local luminance drops sharply relative to surroundings."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0].astype(np.float32)

    # Estimate smooth background illumination to detect sudden local luminance drops
    local_bg = cv2.GaussianBlur(l_channel, (0, 0), sigmaX=bg_sigma, sigmaY=bg_sigma)
    drop_ratio = (local_bg - l_channel) / np.maximum(local_bg, 15.0)

    # Shadows are darker than local background and typically have low saturation
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    shadow_candidates = ((drop_ratio > drop_ratio_thresh) & (saturation < 140)).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = cv2.morphologyEx(shadow_candidates, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    filtered_mask = np.zeros_like(cleaned)
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(filtered_mask, [cnt], -1, 255, thickness=cv2.FILLED)
            boxes.append(cv2.boundingRect(cnt))

    return filtered_mask, boxes
