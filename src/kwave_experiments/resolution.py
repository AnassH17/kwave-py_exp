"""Check whether two known targets produce distinct reconstructed peaks."""

import numpy as np
from scipy.signal import find_peaks

from .reconstruction import Reconstruction
from .scene import Target


def two_target_resolution(image: Reconstruction, targets: tuple[Target, Target]) -> dict:
    first, second = targets
    if np.isclose(first.z_m, second.z_m):
        axis_name = "lateral"
        index = np.argmin(abs(image.z_m - first.z_m))
        axis, profile = image.x_m, image.envelope[index]
        positions = sorted((first.x_m, second.x_m))
    elif np.isclose(first.x_m, second.x_m):
        axis_name = "axial"
        index = np.argmin(abs(image.x_m - first.x_m))
        axis, profile = image.z_m, image.envelope[:, index]
        positions = sorted((first.z_m, second.z_m))
    else:
        raise ValueError("The pair must be separated along one image axis.")

    separation = positions[1] - positions[0]
    peaks, _ = find_peaks(profile)
    matched = []
    for position in positions:
        nearby = peaks[abs(axis[peaks] - position) < separation / 2.0]
        if nearby.size:
            matched.append(int(nearby[np.argmin(abs(axis[nearby] - position))]))

    valley_db = None
    if len(matched) == 2:
        left, right = matched
        weaker_peak = min(profile[left], profile[right])
        valley = profile[left:right + 1].min()
        valley_db = float(20.0 * np.log10(max(float(valley / weaker_peak), 1e-12)))
    return {
        "separation_axis": axis_name,
        "true_separation_mm": float(separation * 1e3),
        "matched_peaks_mm": [float(axis[index] * 1e3) for index in matched],
        "valley_relative_to_weaker_peak_db": valley_db,
        "resolved_at_3db": valley_db is not None and valley_db <= -3.0,
    }
