from __future__ import annotations

import argparse
import json
from pathlib import Path
import cv2

from src.detect_silhouettes import detect_silhouettes
from src.enhance import enhance_image


def compute_iou(box_a: list[int] | tuple[int, ...], box_b: list[int] | tuple[int, ...]) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    union_area = (aw * ah) + (bw * bh) - inter_area
    return inter_area / float(union_area) if union_area > 0 else 0.0


def evaluate(
    raw_dir: Path,
    annotations_path: Path,
    method: str,
    enhance_enabled: bool,
    iou_threshold: float = 0.3,
) -> dict[str, float]:
    data = json.loads(annotations_path.read_text(encoding="utf-8"))

    tp = 0
    fp = 0
    fn = 0

    for filename, gt_items in data.items():
        img_path = raw_dir / filename
        if not img_path.exists():
            continue
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            continue

        proc_img = enhance_image(image, method=method, enabled=enhance_enabled)
        _, preds = detect_silhouettes(proc_img)

        gt_boxes = [item["bbox"] for item in gt_items]
        pred_boxes = [p["bbox"] for p in preds]
        matched_gt: set[int] = set()

        for p_box in pred_boxes:
            best_iou = 0.0
            best_idx = -1
            for idx, g_box in enumerate(gt_boxes):
                if idx in matched_gt:
                    continue
                iou = compute_iou(p_box, g_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_iou >= iou_threshold and best_idx >= 0:
                tp += 1
                matched_gt.add(best_idx)
            else:
                fp += 1

        fn += max(0, len(gt_boxes) - len(matched_gt))

    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate silhouette detection")
    parser.add_argument("--raw-dir", type=str, default="dataset/raw")
    parser.add_argument("--annotations", type=str, default="dataset/annotations/silhouettes_gt.json")
    parser.add_argument("--method", type=str, default="clahe", choices=["clahe", "gamma", "retinex"])
    parser.add_argument("--no-enhance", action="store_true")
    parser.add_argument("--iou", type=float, default=0.3)
    args = parser.parse_args()

    metrics = evaluate(
        raw_dir=Path(args.raw_dir),
        annotations_path=Path(args.annotations),
        method=args.method,
        enhance_enabled=not args.no_enhance,
        iou_threshold=args.iou,
    )
    mode = "no-enhance" if args.no_enhance else args.method
    print(f"Mode: {mode} -> {metrics}")


if __name__ == "__main__":
    main()