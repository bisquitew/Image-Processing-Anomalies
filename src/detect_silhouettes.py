from __future__ import annotations

from typing import Any
import cv2
import numpy as np


def _nms_boxes(
    boxes: list[tuple[int, int, int, int]],
    scores: list[float],
    iou_threshold: float = 0.4,
) -> list[int]:
    """Non-Maximum Suppression for (x, y, w, h) boxes."""
    if not boxes:
        return []

    indices = cv2.dnn.NMSBoxes(
        bboxes=boxes,
        scores=scores,
        score_threshold=0.0,
        nms_threshold=iou_threshold,
    )
    if len(indices) == 0:
        return []
    return [int(i) for i in np.array(indices).flatten()]


def _detect_with_hog(
    image: np.ndarray,
    win_stride: tuple[int, int] = (8, 8),
    padding: tuple[int, int] = (8, 8),
    scale: float = 1.05,
) -> list[dict[str, Any]]:
    """Primary detector using OpenCV's default people HOG + SVM."""
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    h, w = image.shape[:2]
    max_width = 960
    ratio = 1.0
    work_img = image
    if w > max_width:
        ratio = max_width / float(w)
        work_img = cv2.resize(image, (max_width, int(h * ratio)), interpolation=cv2.INTER_AREA)

    rects, weights = hog.detectMultiScale(
        work_img,
        winStride=win_stride,
        padding=padding,
        scale=scale,
    )

    raw_boxes: list[tuple[int, int, int, int]] = []
    raw_scores: list[float] = []

    for (x, y, bw, bh), weight in zip(rects, weights):
        score = float(weight) if np.ndim(weight) == 0 else float(weight[0])
        if score <= 0.1:
            continue
        ox = int(round(x / ratio))
        oy = int(round(y / ratio))
        ow = int(round(bw / ratio))
        oh = int(round(bh / ratio))
        raw_boxes.append((ox, oy, ow, oh))
        raw_scores.append(score)

    keep_indices = _nms_boxes(raw_boxes, raw_scores, iou_threshold=0.35)
    detections: list[dict[str, Any]] = []
    for idx in keep_indices:
        detections.append(
            {
                "bbox": raw_boxes[idx],
                "score": round(raw_scores[idx], 3),
                "source": "hog",
            }
        )
    return detections


def _detect_with_contours_fallback(image: np.ndarray) -> list[dict[str, Any]]:
    """Fallback for faint or backlit human-like silhouettes missed by HOG."""
    h, w = image.shape[:2]
    img_area = float(h * w)
    if img_area == 0:
        return []

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    thresh = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=21,
        C=6,
    )
    edges = cv2.Canny(blurred, threshold1=30, threshold2=90)
    combined = cv2.bitwise_or(thresh, edges)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 9))
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidate_boxes: list[tuple[int, int, int, int]] = []
    candidate_scores: list[float] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.015 * img_area or area > 0.65 * img_area:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw <= 0 or bh <= 0:
            continue

        aspect_ratio = bh / float(bw)
        if 1.15 <= aspect_ratio <= 4.2 and bh >= int(0.18 * h):
            extent = area / float(bw * bh)
            if 0.18 <= extent <= 0.85:
                score = min(0.95, 0.35 + 0.4 * extent)
                candidate_boxes.append((x, y, bw, bh))
                candidate_scores.append(round(float(score), 3))

    keep_indices = _nms_boxes(candidate_boxes, candidate_scores, iou_threshold=0.35)
    detections: list[dict[str, Any]] = []
    for idx in keep_indices:
        detections.append(
            {
                "bbox": candidate_boxes[idx],
                "score": candidate_scores[idx],
                "source": "contour_fallback",
            }
        )
    return detections


def detect_silhouettes(
    image: np.ndarray,
    use_contour_fallback: bool = True,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Detect human-like silhouettes using HOG+SVM with optional contour fallback."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    detections = _detect_with_hog(image)
    if not detections and use_contour_fallback:
        detections = _detect_with_contours_fallback(image)

    for det in detections:
        x, y, bw, bh = det["bbox"]
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w, x + bw)
        y2 = min(h, y + bh)
        if x2 > x1 and y2 > y1:
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, thickness=-1)

    return mask, detections