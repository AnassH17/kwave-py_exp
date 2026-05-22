"""Measure peak location, localization error, and point-spread widths."""

import numpy as np
from scipy.signal import find_peaks

from .reconstruction import Reconstruction
from .scene import Target


def half_max_width(axis: np.ndarray, signal: np.ndarray, peak: int) -> float | None:
    """Find both half-amplitude crossings around the contiguous main lobe."""
    half = signal[peak] / 2.0
    left = np.flatnonzero(signal[:peak] < half)
    right = np.flatnonzero(signal[peak + 1:] < half)
    if not left.size or not right.size:
        return None
    lo = int(left[-1])
    hi = int(peak + 1 + right[0])
    x_lo = np.interp(half, signal[lo:lo + 2], axis[lo:lo + 2])
    x_hi = np.interp(half, signal[hi - 1:hi + 1][::-1], axis[hi - 1:hi + 1][::-1])
    return float(x_hi - x_lo)


def peak_sidelobe_db(profile: np.ndarray, main_peak: int) -> float | None:
    """Compare the strongest secondary peak with the main peak on a 1D cut."""
    peaks, _ = find_peaks(profile)
    secondary = peaks[peaks != main_peak]
    if not secondary.size or profile[main_peak] <= 0:
        return None
    ratio = float(profile[secondary].max() / profile[main_peak])
    return float(20.0 * np.log10(max(ratio, 1e-12)))


def localization_metrics(image: Reconstruction, targets: tuple[Target, ...]) -> dict:
    peak = float(np.max(image.envelope))
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Reconstruction has no positive, finite envelope peak.")
    zi, xi = np.unravel_index(np.argmax(image.envelope), image.envelope.shape)
    x, z = image.x_m[xi], image.z_m[zi]
    nearest = min(targets, key=lambda target: np.hypot(x - target.x_m, z - target.z_m))
    lateral = half_max_width(image.x_m, image.envelope[zi, :], xi)
    axial = half_max_width(image.z_m, image.envelope[:, xi], zi)
    return {
        "peak_x_mm": float(x * 1e3),
        "peak_z_mm": float(z * 1e3),
        "peak_envelope": peak,
        "error_to_nearest_target_mm": float(np.hypot(x - nearest.x_m, z - nearest.z_m) * 1e3),
        "lateral_fwhm_mm": None if lateral is None else lateral * 1e3,
        "axial_fwhm_mm": None if axial is None else axial * 1e3,
        "lateral_peak_sidelobe_db": peak_sidelobe_db(image.envelope[zi, :], xi),
    }
