"""Export raw pressure and probe metadata using the Zea HDF5 schema."""

from pathlib import Path

import numpy as np

from .simulation import ChannelData


def write_acquisition(channels: ChannelData, path: Path) -> None:
    from zea import File

    scene = channels.scene
    n_tx = len(channels.transmit.angles_deg)
    expected = (n_tx, channels.pressure.shape[1], scene.n_elements)
    if channels.pressure.shape != expected or not np.isfinite(channels.pressure).all():
        raise ValueError("Pressure must contain finite values in (transmit, sample, receiver) order.")
    frequency = np.float32(scene.center_frequency_hz)
    scan = {
        "sampling_frequency": np.float32(channels.sampling_hz),
        "center_frequency": frequency,
        "demodulation_frequency": frequency,
        "sound_speed": np.float32(scene.sound_speed_m_s),
        "initial_times": np.zeros(n_tx, dtype=np.float32),
        "t0_delays": channels.transmit.steering_delays(scene).astype(np.float32),
        "tx_apodizations": np.ones((n_tx, scene.n_elements), dtype=np.float32),
        "focus_distances": np.full(n_tx, np.inf, dtype=np.float32),
        "transmit_origins": np.zeros((n_tx, 3), dtype=np.float32),
        "polar_angles": np.deg2rad(channels.transmit.angles_deg).astype(np.float32),
    }
    probe = {
        "name": "simulated_linear_array",
        "type": "linear",
        "probe_geometry": scene.probe_geometry().astype(np.float32),
        "probe_center_frequency": frequency,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    created = File.create(
        path, data={"raw_data": channels.pressure[None, ..., None].astype(np.float32)},
        scan=scan, probe=probe, description="Synthetic k-Wave scattered pressure",
        overwrite=True, warn_missing_optional_fields=False,
    )
    if created is not None:
        created.close()
