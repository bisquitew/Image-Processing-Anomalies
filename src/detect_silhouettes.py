"""Human-like silhouette detection using HOG+SVM and edge-contour analysis."""

from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class SilhouetteDetection:
    """Bounding box and metadata for a detected human-like silhouette."""

    x: int
    y: int
    w: int
    h: int
    score: float
    method: str


def _detect_with_hog(image: np.ndarray, score_thresh: float = 0.25) -> list[SilhouetteDetection]:
    """Run OpenCV's built-in HOG + linear SVM pedestrian detector when available."""
    if not (hasattr(cv2, "HOGDescriptor") and hasattr(cv2, "HOGDescriptor_getDefaultPeopleDetector")):
        return []

    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    # HOG expects images at least 64x128; upscale small images gracefully
    h, w = image.shape[:2]
    scale = 1.0
    working = image
    if h < 160 or w < 128:
        scale = max(160.0 / h, 128.0 / w)
        working = cv2.resize(image, (int(w * scale), int(h * scale)))

    rects, weights = hog.detectMultiScale(working, winStride=(8, 8), padding=(8, 8), scale=1.05)
    detections = []
    for (rx, ry, rw, rh), weight in zip(rects, weights):
        score = float(np.asarray(weight).item())
        if score >= score_thresh:
            detections.append(
                SilhouetteDetection(
                    x=int(rx / scale),
                    y=int(ry / scale),
                    w=int(rw / scale),
                    h=int(rh / scale),
                    score=score,
                    method="hog",
                )
            )
    return detections


def _detect_with_contours(image: np.ndarray, min_area: int = 500) -> list[SilhouetteDetection]:
    """Detect upright silhouette-like contours via edges and morphological closing."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 35, 110)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 13))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    img_area = float(image.shape[0] * image.shape[1])

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > 0.6 * img_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = h / max(w, 1)
        hull = cv2.convexHull(cnt)
        hull_area = max(cv2.contourArea(hull), 1.0)
        solidity = area / hull_area

        # Upright human-like proportions (taller than wide, moderately solid shape)
        if 1.4 <= aspect_ratio <= 4.5 and solidity >= 0.35:
            detections.append(
                SilhouetteDetection(
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    score=round(solidity, 2),
                    method="contour",
                )
            )
    return detections


def detect_silhouettes(image: np.ndarray, min_area: int = 500) -> list[SilhouetteDetection]:
    """Detect human-like silhouettes using HOG+SVM first, falling back to contour geometry."""
    hog_hits = _detect_with_hog(image)
    if hog_hits:
        return hog_hits
    return _detect_with_contours(image, min_area=min_area)
