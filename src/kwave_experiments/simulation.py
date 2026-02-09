"""Run k-Wave Python and isolate the scattered pressure at each receiver."""

from dataclasses import dataclass

import numpy as np

from .scene import Scene
from .transmit import Transmit, pressure_pulse


@dataclass(frozen=True)
class ChannelData:
    """Pressure in (transmit, sample, receiver) order."""

    pressure: np.ndarray
    sampling_hz: float
    scene: Scene
    transmit: Transmit

    @property
    def times_s(self) -> np.ndarray:
        return np.arange(self.pressure.shape[1]) / self.sampling_hz


def simulate(scene: Scene, transmit: Transmit) -> ChannelData:
    """Subtract a background reference run to remove the direct transmit field."""
    from kwave.kgrid import kWaveGrid
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource
    from kwave.kspaceFirstOrder import kspaceFirstOrder

    x, z = scene.grid_axes()
    sensor_mask = scene.sensor_mask(x, z)
    density = scene.density_map(x, z)
    grid = kWaveGrid([x.size, z.size], [scene.spacing_m, scene.spacing_m])
    dt = scene.cfl * scene.spacing_m / scene.sound_speed_m_s
    n_samples = int(np.ceil(scene.duration_s / dt)) + 1
    grid.setTime(n_samples, dt)
    times = np.arange(n_samples) * dt

    target_medium = kWaveMedium(sound_speed=scene.sound_speed_m_s, density=density)
    background = kWaveMedium(
        sound_speed=scene.sound_speed_m_s, density=scene.background_density_kg_m3
    )

    def received_pressure(medium: kWaveMedium, source: kSource) -> np.ndarray:
        result = kspaceFirstOrder(
            grid, medium, source, kSensor(mask=sensor_mask.copy()),
            pml_size=max(8, round(0.0024 / scene.spacing_m)),
            pml_inside=False, backend="python", device="cpu", quiet=True,
        )
        return result["p"]

    traces = []
    for delays in transmit.steering_delays(scene):
        source = kSource()
        source.p_mask = sensor_mask.copy()
        source.p = pressure_pulse(times[None, :] - delays[:, None], scene.center_frequency_hz)
        scattered = received_pressure(target_medium, source) - received_pressure(background, source)
        traces.append(scattered.T)
    pressure = np.asarray(traces, dtype=np.float32)
    expected_shape = (len(transmit.angles_deg), n_samples, scene.n_elements)
    if pressure.shape != expected_shape or not np.isfinite(pressure).all():
        raise ValueError(f"Invalid k-Wave output shape or samples: {pressure.shape}")
    return ChannelData(pressure, 1.0 / dt, scene, transmit)
