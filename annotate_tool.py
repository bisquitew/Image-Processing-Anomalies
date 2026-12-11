from __future__ import annotations

import json
from pathlib import Path
import cv2

RAW_DIR = Path("dataset/raw")
OUT_JSON = Path("dataset/annotations/silhouettes_gt.json")

OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
annotations: dict[str, list[dict[str, object]]] = (
    json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
)

drawing = False
start_pt = (-1, -1)
current_boxes: list[list[int]] = []
base_img = None
display_img = None


def redraw() -> None:
    global display_img
    assert base_img is not None
    display_img = base_img.copy()
    for x, y, w, h in current_boxes:
        cv2.rectangle(display_img, (x, y), (x + w, y + h), (0, 255, 0), 2)


def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
    global drawing, start_pt, display_img
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_pt = (x, y)
    elif event == cv2.EVENT_MOUSEMOVE and drawing and base_img is not None:
        display_img = base_img.copy()
        for bx, by, bw, bh in current_boxes:
            cv2.rectangle(display_img, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
        cv2.rectangle(display_img, start_pt, (x, y), (0, 255, 255), 2)
    elif event == cv2.EVENT_LBUTTONUP and drawing:
        drawing = False
        x1, y1 = min(start_pt[0], x), min(start_pt[1], y)
        x2, y2 = max(start_pt[0], x), max(start_pt[1], y)
        if x2 - x1 > 5 and y2 - y1 > 5:
            current_boxes.append([x1, y1, x2 - x1, y2 - y1])
        redraw()


def main() -> None:
    global base_img, current_boxes
    images = sorted([p for p in RAW_DIR.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    cv2.namedWindow("Annotator")
    cv2.setMouseCallback("Annotator", on_mouse)

    for img_path in images:
        base_img = cv2.imread(str(img_path))
        if base_img is None:
            continue
        existing = annotations.get(img_path.name, [])
        current_boxes = [list(item["bbox"]) for item in existing]
        redraw()

        print(f"Imagine: {img_path.name} | [drag] box | [s] save & next | [c] clear | [n] skip | [q] quit")
        while True:
            cv2.imshow("Annotator", display_img)
            key = cv2.waitKey(20) & 0xFF
            if key == ord("c"):
                current_boxes = []
                redraw()
            elif key == ord("s"):
                annotations[img_path.name] = [{"bbox": b, "label": "human"} for b in current_boxes]
                OUT_JSON.write_text(json.dumps(annotations, indent=2), encoding="utf-8")
                print(f"  Salvat {len(current_boxes)} box-uri pentru {img_path.name}")
                break
            elif key == ord("n"):
                break
            elif key == ord("q"):
                cv2.destroyAllWindows()
                return

    cv2.destroyAllWindows()
    print("Gata! Etichetele sunt în:", OUT_JSON)


if __name__ == "__main__":
    main()