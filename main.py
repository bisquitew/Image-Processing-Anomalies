"""CLI entry point for low-light image anomaly detection."""

import argparse
from pathlib import Path
import cv2

from src.enhance import ENHANCERS
from src.pipeline import create_synthetic_demo_image, process_image, render_comparison_grid

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Low-Light Anomaly Detection Pipeline")
    parser.add_argument("--input", type=Path, default=Path("dataset/raw"), help="Input image file or directory")
    parser.add_argument("--output", type=Path, default=Path("results"), help="Directory to save output grids")
    parser.add_argument("--method", choices=list(ENHANCERS.keys()), default="clahe", help="Enhancement algorithm")
    parser.add_argument("--no-enhance", action="store_true", help="Skip enhancement (baseline comparison)")
    parser.add_argument("--demo", action="store_true", help="Generate and run on a synthetic low-light test image")
    return parser.parse_args()


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(p for p in input_path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    return []


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if args.demo:
        demo_path = Path("dataset/raw/synthetic_demo.png")
        create_synthetic_demo_image(demo_path)
        image_paths = [demo_path]
    else:
        image_paths = collect_images(args.input)

    if not image_paths:
        print(f"No images found in '{args.input}'. Add images there or run: python3 main.py --demo")
        return

    method_label = "none" if args.no_enhance else args.method
    for img_path in image_paths:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"[WARN] Skipping unreadable image: {img_path}")
            continue

        result = process_image(image, method=args.method, enable_enhance=not args.no_enhance)
        grid = render_comparison_grid(result, method_label=method_label)

        out_file = args.output / f"{img_path.stem}_{method_label}_grid.png"
        cv2.imwrite(str(out_file), grid)
        print(
            f"{img_path.name} -> {out_file} | "
            f"lum: {result.raw_mean_luminance:.1f}->{result.enhanced_mean_luminance:.1f}, "
            f"contrast: {result.raw_contrast:.1f}->{result.enhanced_contrast:.1f}, "
            f"lights={len(result.light_boxes)}, shadows={len(result.shadow_boxes)}, "
            f"silhouettes={len(result.silhouettes)}"
        )


if __name__ == "__main__":
    main()
