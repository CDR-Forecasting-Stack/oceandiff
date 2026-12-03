"""Thresholded UNet+CorrDiff blend for precipitation (tp).

CorrDiff's diffusion residual restores small-scale rain texture, but it
perturbs the field everywhere, including light/no-rain areas where that
texture is just noise. This optional blend keeps the diffusion value only
where the deterministic UNet itself predicts rain.

It is OFF by default for OceanDiff: the reference global inference scripts do
not apply it, and no threshold has been tuned for the global checkpoints
(0.02 mm/hr was tuned for CoastDiff). Enable with `--rain-filter-mm`.

    blended = where(unet_tp_mm > threshold_mm, corrdiff, unet)

applied per ensemble member, using UNet's OWN predicted rain to decide
where diffusion detail is trusted.
"""
import numpy as np

from .data.transforms import precip_inv

def apply_rain_filter(corrdiff_tp_log: np.ndarray, unet_tp_log: np.ndarray,
                       threshold_mm: float) -> np.ndarray:
    """corrdiff_tp_log: (H,W) or (E,H,W), unet_tp_log: (H,W) -- both still in
    the internal log10(1+mm/hr) representation (call this BEFORE converting to
    mm for output). Returns an array shaped like corrdiff_tp_log."""
    mask = precip_inv(unet_tp_log) > threshold_mm  # (H,W) bool
    return np.where(mask, corrdiff_tp_log, unet_tp_log)
