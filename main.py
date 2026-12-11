from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np

from src.pipeline import process_image, run_pipeline_on_folder


def generate_synthetic_demo_image(width: int = 640, height: int = 480) -> np.ndarray:
    """Create a synthetic low-light image with glare, shadow, and a silhouette."""
    rng = np.random.default_rng(42)
    noise = rng.normal(loc=18.0, scale=6.0, size=(height, width, 3))
    scene = np.clip(noise, 0, 255).astype(np.uint8)

    # Simulated dark shadow patch on the left
    cv2.rectangle(scene, (30, 140), (210, 420), (6, 6, 8), thickness=-1)

    # Simulated bright headlight / glare spot on the upper right
    cv2.circle(scene, (510, 120), 65, (210, 235, 255), thickness=-1)
    cv2.circle(scene, (510, 120), 28, (255, 255, 255), thickness=-1)
    scene = cv2.GaussianBlur(scene, (15, 15), 0)

    # Simulated human-like silhouette (head + torso + legs) near center
    cx = width // 2
    cv2.circle(scene, (cx, 150), 24, (36, 36, 38), thickness=-1)
    cv2.rectangle(scene, (cx - 32, 176), (cx + 32, 300), (36, 36, 38), thickness=-1)
    cv2.rectangle(scene, (cx - 28, 300), (cx - 6, 415), (34, 34, 36), thickness=-1)
    cv2.rectangle(scene, (cx + 6, 300), (cx + 28, 415), (34, 34, 36), thickness=-1)

    return scene


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Low-Light Image Anomaly Detection CLI")
    parser.add_argument("--input", type=str, default="dataset/raw", help="Input image folder")
    parser.add_argument("--output", type=str, default="results", help="Output results folder")
    parser.add_argument(
        "--method",
        type=str,
        default="clahe",
        choices=["clahe", "gamma", "retinex"],
        help="Enhancement method",
    )
    parser.add_argument(
        "--no-enhance",
        action="store_true",
        help="Skip enhancement and run detectors on raw images",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run immediately on a generated synthetic low-light image",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    enhance_enabled = not args.no_enhance

    if args.demo:
        demo_img = generate_synthetic_demo_image()
        demo_raw_path = out_dir / "demo_synthetic_input.png"
        cv2.imwrite(str(demo_raw_path), demo_img)

        result = process_image(
            image=demo_img,
            method=args.method,
            enhance_enabled=enhance_enabled,
        )
        suffix = "no_enhance" if not enhance_enabled else args.method
        grid_path = out_dir / f"demo_{suffix}_grid.png"
        cv2.imwrite(str(grid_path), result["grid"])
        print(f"Saved demo grid to: {grid_path}")
        print(f"Detected silhouettes: {len(result['silhouette_detections'])}")
        for det in result["silhouette_detections"]:
            print("  ->", det)
        return

    summaries = run_pipeline_on_folder(
        input_dir=args.input,
        output_dir=out_dir,
        method=args.method,
        enhance_enabled=enhance_enabled,
    )
    print(f"Processed {len(summaries)} image(s).")
    for item in summaries:
        print(f"  - {item['file']}: {item['silhouettes_count']} silhouette(s) -> {item['output']}")


if __name__ == "__main__":
    main()