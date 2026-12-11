from __future__ import annotations

from pathlib import Path
from typing import Any
import cv2
import numpy as np

from src.detect_lights import detect_lights
from src.detect_shadows import detect_shadows
from src.detect_silhouettes import detect_silhouettes
from src.enhance import enhance_image


def _mask_to_overlay(base_bgr: np.ndarray, mask: np.ndarray, color_bgr: tuple[int, int, int]) -> np.ndarray:
    """Blend a single-channel mask onto a BGR image using a tint color."""
    out = base_bgr.copy()
    if mask is None or mask.size == 0:
        return out

    if mask.ndim == 3:
        mask_2d = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    else:
        mask_2d = mask

    active = mask_2d > 0
    if not np.any(active):
        return out

    colored = np.zeros_like(base_bgr)
    colored[active] = color_bgr
    out[active] = cv2.addWeighted(base_bgr[active], 0.55, colored[active], 0.45, 0)
    return out


def _draw_silhouette_boxes(image_bgr: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
    """Draw bounding boxes and source/score labels for detected silhouettes."""
    vis = image_bgr.copy()
    for det in detections:
        x, y, w, h = det["bbox"]
        source = det.get("source", "det")
        score = det.get("score", 0.0)
        color = (0, 255, 0) if source == "hog" else (0, 200, 255)

        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
        label = f"{source}: {score:.2f}"
        label_y = max(18, y - 6)
        cv2.putText(
            vis,
            label,
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return vis


def _add_panel_title(panel_bgr: np.ndarray, title: str) -> np.ndarray:
    """Add a compact header bar above a diagnostic tile."""
    h, w = panel_bgr.shape[:2]
    bar_h = 28
    canvas = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    canvas[:bar_h, :] = (25, 25, 25)
    canvas[bar_h:, :] = panel_bgr
    cv2.putText(
        canvas,
        title,
        (8, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    return canvas


def build_diagnostic_grid(
    original: np.ndarray,
    enhanced: np.ndarray,
    light_mask: np.ndarray,
    shadow_mask: np.ndarray,
    silhouettes: list[dict[str, Any]],
    method_label: str,
) -> np.ndarray:
    """Build a 5-panel horizontal diagnostic strip."""
    target_h = 320
    target_w = 420

    def prep(img: np.ndarray) -> np.ndarray:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)

    orig_r = prep(original)
    enh_r = prep(enhanced)
    light_vis = prep(_mask_to_overlay(enhanced, light_mask, (0, 255, 255)))
    shadow_vis = prep(_mask_to_overlay(enhanced, shadow_mask, (255, 100, 0)))
    sil_vis = prep(_draw_silhouette_boxes(enhanced, silhouettes))

    panels = [
        _add_panel_title(orig_r, "1. Original"),
        _add_panel_title(enh_r, f"2. Enhanced ({method_label})"),
        _add_panel_title(light_vis, "3. Light Anomalies"),
        _add_panel_title(shadow_vis, "4. Shadow Anomalies"),
        _add_panel_title(sil_vis, f"5. Silhouettes ({len(silhouettes)})"),
    ]
    return np.hstack(panels)


def process_image(
    image: np.ndarray,
    method: str = "clahe",
    enhance_enabled: bool = True,
) -> dict[str, Any]:
    """Run full anomaly detection pipeline on a single BGR uint8 image."""
    enhanced = enhance_image(image, method=method, enabled=enhance_enabled)
    light_mask, light_dets = detect_lights(enhanced)
    shadow_mask, shadow_dets = detect_shadows(enhanced)
    silhouette_mask, silhouette_dets = detect_silhouettes(enhanced)

    mode_label = "no-enhance" if not enhance_enabled else method
    grid = build_diagnostic_grid(
        original=image,
        enhanced=enhanced,
        light_mask=light_mask,
        shadow_mask=shadow_mask,
        silhouettes=silhouette_dets,
        method_label=mode_label,
    )

    return {
        "enhanced": enhanced,
        "light_mask": light_mask,
        "light_detections": light_dets,
        "shadow_mask": shadow_mask,
        "shadow_detections": shadow_dets,
        "silhouette_mask": silhouette_mask,
        "silhouette_detections": silhouette_dets,
        "grid": grid,
    }


def run_pipeline_on_folder(
    input_dir: str | Path,
    output_dir: str | Path,
    method: str = "clahe",
    enhance_enabled: bool = True,
) -> list[dict[str, Any]]:
    """" Process all supported images in `input_dir` and save diagnostic grids to `output_dir`."""
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    image_files = sorted([p for p in in_path.iterdir() if p.is_file() and p.suffix.lower() in exts])

    summaries: list[dict[str, Any]] = []
    for img_file in image_files:
        image = cv2.imread(str(img_file), cv2.IMREAD_COLOR)
        if image is None:
            continue

        result = process_image(image=image, method=method, enhance_enabled=enhance_enabled)
        suffix = "no_enhance" if not enhance_enabled else method
        out_file = out_path / f"{img_file.stem}_{suffix}_grid.png"
        cv2.imwrite(str(out_file), result["grid"])

        summaries.append(
            {
                "file": img_file.name,
                "output": str(out_file),
                "silhouettes_count": len(result["silhouette_detections"]),
                "silhouette_sources": [d["source"] for d in result["silhouette_detections"]],
            }
        )

    return summaries