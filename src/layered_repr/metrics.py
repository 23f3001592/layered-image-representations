"""Quantitative evaluation metrics for layered & intrinsic decomposition."""

from __future__ import annotations

from typing import Dict

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_image_metrics(
    target_rgb: np.ndarray,
    recon_rgb: np.ndarray,
    mask: np.ndarray | None = None,
) -> Dict[str, float]:
    """Compute PSNR (dB), SSIM, MAE, and RMSE between uint8/float RGB images.

    Parameters
    ----------
    target_rgb, recon_rgb : np.ndarray
        Arrays of shape (H, W, 3) in [0, 1] float or [0, 255] uint8.
    mask : np.ndarray | None
        Optional boolean/float mask of shape (H, W) specifying evaluation pixels.
    """
    t = target_rgb.astype(np.float32)
    r = recon_rgb.astype(np.float32)
    if t.max() > 1.5:
        t = t / 255.0
    if r.max() > 1.5:
        r = r / 255.0
    t = np.clip(t, 0.0, 1.0)
    r = np.clip(r, 0.0, 1.0)

    if mask is not None:
        m = mask.astype(bool)
        if m.sum() < 16:
            return {"psnr": float("nan"), "ssim": float("nan"), "mae": float("nan"), "rmse": float("nan")}
        diff = np.abs(t[m] - r[m])
        mae = float(diff.mean())
        rmse = float(np.sqrt(np.mean((t[m] - r[m]) ** 2)))
        psnr = float(min(99.0, 20.0 * np.log10(1.0 / max(rmse, 1e-8))))
        # Compute SSIM on masked composite against neutral background for stability
        t_m = np.where(m[..., None], t, 0.0)
        r_m = np.where(m[..., None], r, 0.0)
        ssim = float(structural_similarity(t_m, r_m, channel_axis=2, data_range=1.0))
        return {"psnr": round(psnr, 3), "ssim": round(ssim, 4), "mae": round(mae, 5), "rmse": round(rmse, 5)}

    mae = float(np.mean(np.abs(t - r)))
    rmse = float(np.sqrt(np.mean((t - r) ** 2)))
    psnr = float(peak_signal_noise_ratio(t, r, data_range=1.0)) if rmse > 1e-8 else 99.0
    ssim = float(structural_similarity(t, r, channel_axis=2, data_range=1.0))
    return {"psnr": round(psnr, 3), "ssim": round(ssim, 4), "mae": round(mae, 5), "rmse": round(rmse, 5)}


def depth_separation_margin(layer_medians_near_to_far: list[float]) -> float:
    """Average pairwise depth gap between consecutive depth-ordered layers."""
    if len(layer_medians_near_to_far) < 2:
        return 0.0
    diffs = [
        layer_medians_near_to_far[i] - layer_medians_near_to_far[i + 1]
        for i in range(len(layer_medians_near_to_far) - 1)
    ]
    return round(float(np.mean(diffs)), 4)
