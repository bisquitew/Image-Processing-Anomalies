"""Low-light image denoising and contrast enhancement methods."""

import cv2
import numpy as np


def denoise_image(image: np.ndarray, diameter: int = 7, sigma_color: float = 50.0, sigma_space: float = 50.0) -> np.ndarray:
    """Apply edge-preserving bilateral filtering to suppress low-light sensor noise."""
    return cv2.bilateralFilter(image, d=diameter, sigmaColor=sigma_color, sigmaSpace=sigma_space)


def apply_clahe(image: np.ndarray, clip_limit: float = 2.5, tile_grid_size: tuple[int, int] = (8, 8)) -> np.ndarray:
    """Enhance local contrast on the LAB luminance channel using CLAHE."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    enhanced_l = clahe.apply(l_channel)
    merged = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def apply_adaptive_gamma(image: np.ndarray, target_mean: float = 0.42) -> np.ndarray:
    """Brighten dark images via gamma correction estimated from mean luminance."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean_val = max(float(np.mean(gray)) / 255.0, 1e-3)
    gamma = np.clip(np.log(target_mean) / np.log(mean_val), 0.25, 2.5)
    lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image, lut)


def apply_ssr(image: np.ndarray, sigma: float = 40.0) -> np.ndarray:
    """Apply Single-Scale Retinex (SSR) on the luminance channel to separate illumination and reflectance."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    l_float = l_channel.astype(np.float32) + 1.0
    illumination = cv2.GaussianBlur(l_float, (0, 0), sigmaX=sigma, sigmaY=sigma) + 1.0
    reflectance = np.log(l_float) - np.log(illumination)

    # Stretch reflectance robustly using 2nd and 98th percentiles to avoid outlier clipping
    low, high = np.percentile(reflectance, (2.0, 98.0))
    scaled = np.clip((reflectance - low) / max(high - low, 1e-5), 0.0, 1.0)
    enhanced_l = (scaled * 255.0).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((enhanced_l, a_channel, b_channel)), cv2.COLOR_LAB2BGR)


ENHANCERS = {
    "clahe": apply_clahe,
    "gamma": apply_adaptive_gamma,
    "retinex": apply_ssr,
}


def enhance_low_light(image: np.ndarray, method: str = "clahe", denoise: bool = True) -> np.ndarray:
    """Run optional denoising followed by the chosen low-light enhancement method."""
    if method not in ENHANCERS:
        valid = ", ".join(ENHANCERS.keys())
        raise ValueError(f"Unknown enhancement method '{method}'. Choose from: {valid}")
    working = denoise_image(image) if denoise else image.copy()
    return ENHANCERS[method](working)
