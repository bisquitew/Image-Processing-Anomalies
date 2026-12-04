# Low-Light Image Anomaly Detection

Image Processing Lab project exploring **anomaly detection in low-light photography** (nighttime phone captures and security/CCTV footage), focusing on:
1. **Unexpected light anomalies** (bright spots, glare, flashlights, headlights, lens bloom)
2. **Shadow anomalies** (abnormally dark/cast shadow regions vs. background)
3. **Human-like silhouettes** (faint or backlit human figures hidden in dark scenes)

---

## Project Structure

```text
IP-PROJECT/
├── dataset/
│   ├── raw/                  # Curated sample images (phone, CCTV, ExDark subset)
│   ├── annotations/          # Optional ground-truth labels / masks
│   └── README.md             # Dataset sourcing & GitHub size guidelines
├── src/
│   ├── __init__.py
│   ├── enhance.py            # Low-light enhancement (Denoising, Gamma, CLAHE, SSR/MSR)
│   ├── detect_lights.py      # Bright-spot & glare anomaly detection
│   ├── detect_shadows.py     # Luminance/chromaticity-based shadow segmentation
│   ├── detect_silhouettes.py # Human-like figure detection (HOG+SVM & contour fallback)
│   └── pipeline.py           # End-to-end processing & side-by-side visualization
├── results/                  # Generated diagnostic grids & outputs
├── main.py                   # CLI entry point
├── requirements.txt          # Python dependencies
└── README.md
```

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(The starter pipeline in `src/` only requires `opencv-python` and `numpy` to run.)*

---

## Quick Start

1. Place `.jpg` / `.png` low-light images inside `dataset/raw/`.
2. Run the baseline pipeline:

```bash
python3 main.py --input dataset/raw --output results --method clahe
```

Available enhancement methods (`--method`):
- `clahe` *(default)*: Non-local/bilateral denoising + CLAHE on the `LAB` luminance channel.
- `gamma`: Denoising + adaptive gamma correction.
- `retinex`: Denoising + Single-Scale Retinex (SSR) illumination/reflectance separation.

To generate a synthetic low-light test image (with simulated glare, shadow, and a human-like silhouette) and run the pipeline on it immediately:

```bash
python3 main.py --demo
```

---

## Team Division (2-Person Lab Plan)

| Role | Focus | Primary Modules |
| :--- | :--- | :--- |
| **Member 1** | Low-light enhancement, denoising, light & shadow segmentation | `src/enhance.py`, `src/detect_lights.py`, `src/detect_shadows.py` |
| **Member 2** | Silhouette detection, dataset curation, evaluation & visualization | `src/detect_silhouettes.py`, `src/pipeline.py`, `dataset/` |

---

## Research & Next Experiments
- **Raw vs. Enhanced Detection Benchmark**: Compare silhouette detection recall before and after enhancement (`--no-enhance` vs. `clahe` vs. `retinex`).
- **Quality Metrics**: Measure contrast, entropy, and PSNR/SSIM (using paired dark/bright images from the LOL dataset).
- **Optional Deep Learning Comparison**: Compare classical `HOG + SVM` / contour analysis against `YOLOv8` or `Zero-DCE` on ExDark & custom captures.
