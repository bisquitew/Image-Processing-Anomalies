# Dataset Guide

## Folder Layout
- `dataset/raw/`: Place your curated test images here (phone night photos, CCTV frames, or sampled ExDark images).
- `dataset/annotations/`: Place bounding-box labels (CSV, JSON, or YOLO `.txt`) or binary masks here for evaluation.
- `dataset/external/` *(git-ignored)*: Store large full datasets downloaded from the web so they don't exceed GitHub's file/repo size limits.

## Recommended Datasets
1. **ExDark (Exclusively Dark)**: https://github.com/cs-chan/Exclusively-Dark-Image-Dataset
   - 7,363 real low-light images categorized by 10 illumination conditions (including *Low*, *Single*, *Strong*, *Shadow*) and 12 object classes (including *People*).
2. **LLVIP**: https://github.com/bupt-ai-cz/LLVIP
   - Nighttime surveillance perspective with pedestrian annotations in dark scenes.
3. **LOL (Low-Light) Dataset**:
   - Paired low-light / normal-light images for evaluating enhancement quality (PSNR / SSIM).
4. **Custom Captures**:
   - Take 30–60 photos with phones at night or in dark rooms (empty dark scenes vs. scenes with people silhouettes, flashlights, or cast shadows).

## GitHub Upload Rule
Keep files committed under `dataset/raw/` reasonably small (e.g., 30–100 curated images, well under 100 MB total). Do **not** commit multi-gigabyte archives to Git.
