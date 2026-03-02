"""Reconstruct compatible Zea HDF5 acquisitions on a common 2D grid."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Reconstruction:
    envelope: np.ndarray
    x_m: np.ndarray
    z_m: np.ndarray


def reconstruct(
    path: Path, *, sound_speed_m_s: float | None = None,
) -> Reconstruction:
    """Run Zea's delay-and-sum beamformer and retain the linear envelope."""
    from zea import File, Pipeline
    from zea.ops import ApplyWindow, Beamform, Demodulate, EnvelopeDetect

    overrides = {
        "xlims": (-0.0072, 0.0072),
        "zlims": (0.0072, 0.018),
        "grid_size_x": 121,
        "grid_size_z": 91,
        "f_number": 0.0,
    }
    if sound_speed_m_s is not None:
        overrides["sound_speed"] = sound_speed_m_s
    with File(path) as acquisition:
        frame = acquisition.data.raw_data[0]
        parameters = acquisition.load_parameters(**overrides)

    pipeline = Pipeline([
        ApplyWindow(), Demodulate(), Beamform(beamformer="delay_and_sum", patch_size=1024),
        EnvelopeDetect(),
    ], with_batch_dim=False, device="cpu")
    inputs = pipeline.prepare_parameters(parameters)
    image = np.asarray(pipeline(data=frame, **inputs)["data"])
    grid = parameters.grid
    image = np.squeeze(image)
    if image.shape != grid.shape[:-1] or not np.isfinite(image).all():
        raise ValueError(f"Zea returned an invalid envelope: {image.shape}")
    return Reconstruction(image, grid[0, :, 0], grid[:, 0, 2])
