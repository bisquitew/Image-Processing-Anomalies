"""End-to-end low-light anomaly detection pipeline and visualization utilities."""

from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np

from src.detect_lights import detect_light_anomalies
from src.detect_shadows import detect_shadow_anomalies
from src.detect_silhouettes import SilhouetteDetection, detect_silhouettes
from src.enhance import enhance_low_light


@dataclass
class PipelineResult:
    """Outputs and summary statistics for one processed image."""

    raw: np.ndarray
    enhanced: np.ndarray
    light_mask: np.ndarray
    light_boxes: list[tuple[int, int, int, int]]
    shadow_mask: np.ndarray
    shadow_boxes: list[tuple[int, int, int, int]]
    silhouettes: list[SilhouetteDetection]
    raw_mean_luminance: float
    enhanced_mean_luminance: float
    raw_contrast: float
    enhanced_contrast: float


def _luminance_stats(image: np.ndarray) -> tuple[float, float]:
    """Return mean luminance and RMS contrast (std dev of grayscale intensity)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray)), float(np.std(gray))


def process_image(image: np.ndarray, method: str = "clahe", enable_enhance: bool = True) -> PipelineResult:
    """Run enhancement, light/shadow anomaly segmentation, and silhouette detection."""
    enhanced = enhance_low_light(image, method=method, denoise=True) if enable_enhance else image.copy()

    # Detect light peaks on raw image to preserve saturated highlights before tone mapping
    light_mask, light_boxes = detect_light_anomalies(image)
    # Detect shadows and silhouettes on enhanced image where dark detail is recovered
    shadow_mask, shadow_boxes = detect_shadow_anomalies(enhanced)
    silhouettes = detect_silhouettes(enhanced)

    raw_mean, raw_std = _luminance_stats(image)
    enh_mean, enh_std = _luminance_stats(enhanced)

    return PipelineResult(
        raw=image,
        enhanced=enhanced,
        light_mask=light_mask,
        light_boxes=light_boxes,
        shadow_mask=shadow_mask,
        shadow_boxes=shadow_boxes,
        silhouettes=silhouettes,
        raw_mean_luminance=raw_mean,
        enhanced_mean_luminance=enh_mean,
        raw_contrast=raw_std,
        enhanced_contrast=enh_std,
    )


def _label_panel(panel: np.ndarray, title: str) -> np.ndarray:
    """Add a compact dark header bar with title text onto an image panel."""
    annotated = panel.copy()
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 28), (20, 20, 20), thickness=-1)
    cv2.putText(annotated, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
    return annotated


def _overlay_mask(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], boxes: list[tuple[int, int, int, int]]) -> np.ndarray:
    """Tint masked pixels and draw bounding boxes onto a copy of image."""
    overlay = image.copy()
    colored = np.zeros_like(image)
    colored[mask > 0] = color
    blended = cv2.addWeighted(overlay, 0.75, colored, 0.45, 0)
    for x, y, w, h in boxes:
        cv2.rectangle(blended, (x, y), (x + w, y + h), color, 2)
    return blended


def render_comparison_grid(result: PipelineResult, method_label: str) -> np.ndarray:
    """Render a 2x2 diagnostic grid: Raw, Enhanced + Silhouettes, Lights, and Shadows."""
    target_w, target_h = 480, 360

    raw_panel = _label_panel(cv2.resize(result.raw, (target_w, target_h)), "1. Raw Low-Light Input")

    enh_with_boxes = result.enhanced.copy()
    for det in result.silhouettes:
        cv2.rectangle(enh_with_boxes, (det.x, det.y), (det.x + det.w, det.y + det.h), (0, 255, 0), 2)
        cv2.putText(
            enh_with_boxes,
            f"Silhouette ({det.method}:{det.score:.2f})",
            (det.x, max(det.y - 6, 36)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    enh_panel = _label_panel(
        cv2.resize(enh_with_boxes, (target_w, target_h)),
        f"2. Enhanced ({method_label}) + Silhouettes ({len(result.silhouettes)})",
    )

    lights_vis = _overlay_mask(result.raw, result.light_mask, (0, 220, 255), result.light_boxes)
    lights_panel = _label_panel(
        cv2.resize(lights_vis, (target_w, target_h)),
        f"3. Light Anomalies ({len(result.light_boxes)})",
    )

    shadows_vis = _overlay_mask(result.enhanced, result.shadow_mask, (255, 100, 100), result.shadow_boxes)
    shadows_panel = _label_panel(
        cv2.resize(shadows_vis, (target_w, target_h)),
        f"4. Shadow Anomalies ({len(result.shadow_boxes)})",
    )

    top_row = np.hstack((raw_panel, enh_panel))
    bottom_row = np.hstack((lights_panel, shadows_panel))
    return np.vstack((top_row, bottom_row))


def create_synthetic_demo_image(output_path: Path) -> Path:
    """Generate a synthetic dark scene containing glare, a cast shadow, and a silhouette."""
    rng = np.random.default_rng(42)
    h, w = 480, 640

    # Dim nighttime wall/corridor gradient
    base = np.zeros((h, w, 3), dtype=np.float32)
    y_grad = np.linspace(18, 42, h, dtype=np.float32)[:, None, None]
    base[:] = y_grad

    # Add a soft wall shadow region on the left
    cv2.ellipse(base, (150, 320), (85, 110), 10, 0, 360, (6, 6, 8), -1)
    base = cv2.GaussianBlur(base, (31, 31), 0)

    # Add a faint human-like silhouette on the right
    cv2.circle(base, (460, 170), 22, (8, 8, 10), -1)  # head
    cv2.ellipse(base, (460, 265), (34, 72), 0, 0, 360, (8, 8, 10), -1)  # torso
    cv2.rectangle(base, (434, 325), (454, 415), (8, 8, 10), -1)  # left leg
    cv2.rectangle(base, (466, 325), (486, 415), (8, 8, 10), -1)  # right leg

    # Add a bright flashlight/streetlamp glare anomaly at top-left
    glare = np.zeros_like(base)
    cv2.circle(glare, (120, 95), 36, (90, 90, 110), -1)
    glare = cv2.GaussianBlur(glare, (31, 31), 0)
    cv2.circle(glare, (120, 95), 10, (255, 255, 255), -1)
    base = np.clip(base + glare, 0, 255)

    # Simulate low-light ISO sensor noise
    noise = rng.normal(0.0, 3.5, size=base.shape).astype(np.float32)
    noisy = np.clip(base + noise, 0, 255).astype(np.uint8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), noisy)
    return output_path
