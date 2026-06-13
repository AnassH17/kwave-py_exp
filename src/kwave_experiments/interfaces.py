"""Measure echo responses near known material interfaces."""

import numpy as np

from .reconstruction import Reconstruction
from .scene import Scene


def interface_metrics(image: Reconstruction, scene: Scene) -> list[dict]:
    """Sample a vertical cut at each interface and find nearby envelope peaks."""
    probes = [(layer.name, 0.0, float(layer.depth_at(0.0))) for layer in scene.layers]
    for target in scene.targets:
        probes.extend([
            (f"{target.name} front", target.x_m, target.z_m - target.radius_m),
            (f"{target.name} back", target.x_m, target.z_m + target.radius_m),
        ])

    image_peak = float(image.envelope.max())
    if not np.isfinite(image_peak) or image_peak <= 0:
        raise ValueError("Interface measurements require a positive finite envelope peak.")
    rows = []
    for name, x_m, depth_m in probes:
        xi = int(np.argmin(abs(image.x_m - x_m)))
        # Restrict the search to within 0.6 mm of the nominal physical boundary.
        nearby = np.flatnonzero(abs(image.z_m - depth_m) <= 0.0006)
        row = {
            "interface": name,
            "x_mm": float(x_m * 1e3),
            "physical_depth_mm": float(depth_m * 1e3),
            "peak_depth_mm": None,
            "peak_relative_db": None,
        }
        if nearby.size and image.x_m[0] <= x_m <= image.x_m[-1]:
            zi = nearby[np.argmax(image.envelope[nearby, xi])]
            peak = float(image.envelope[zi, xi])
            row["peak_depth_mm"] = float(image.z_m[zi] * 1e3)
            row["peak_relative_db"] = float(20 * np.log10(max(peak / image_peak, 1e-12)))
        rows.append(row)
    return rows
