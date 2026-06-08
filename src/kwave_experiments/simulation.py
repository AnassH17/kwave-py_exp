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


def time_grid(shape, spacing_m, cfl, maximum_speed_m_s, duration_s):
    """Use one sample clock for compatible transmit, reference, and sensor runs."""
    from kwave.kgrid import kWaveGrid

    grid = kWaveGrid(list(shape), [spacing_m] * len(shape))
    dt = cfl * spacing_m / maximum_speed_m_s
    n_samples = int(np.ceil(duration_s / dt)) + 1
    grid.setTime(n_samples, dt)
    return grid, np.arange(n_samples) * dt, dt


def solve_pressure(grid, medium, source, sensor, spacing_m):
    """Run the CPU solver with absorbing layers outside the physical grid."""
    from kwave.kspaceFirstOrder import kspaceFirstOrder

    return kspaceFirstOrder(
        grid, medium, source, sensor,
        pml_size=max(8, round(0.0024 / spacing_m)),
        pml_inside=False, backend="python", device="cpu", quiet=True,
    )


def simulate(scene: Scene, transmit: Transmit) -> ChannelData:
    """Subtract a background reference run to remove the direct transmit field."""
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource

    x, z = scene.grid_axes()
    sensor_mask = scene.sensor_mask(x, z)
    speed, density = scene.material_maps(x, z)
    maximum_speed = max(float(speed.max()), scene.sound_speed_m_s)
    homogeneous_speed = np.all(speed == scene.sound_speed_m_s)
    grid, times, dt = time_grid(
        (x.size, z.size), scene.spacing_m, scene.cfl, maximum_speed, scene.duration_s,
    )

    target_medium = kWaveMedium(
        sound_speed=scene.sound_speed_m_s if homogeneous_speed else speed, density=density,
    )
    background = kWaveMedium(
        sound_speed=scene.sound_speed_m_s, density=scene.background_density_kg_m3
    )

    def received_pressure(medium: kWaveMedium, source: kSource) -> np.ndarray:
        result = solve_pressure(
            grid, medium, source, kSensor(mask=sensor_mask.copy()), scene.spacing_m,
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
    expected_shape = (len(transmit.angles_deg), times.size, scene.n_elements)
    if pressure.shape != expected_shape or not np.isfinite(pressure).all():
        raise ValueError(f"Invalid k-Wave output shape or samples: {pressure.shape}")
    return ChannelData(pressure, 1.0 / dt, scene, transmit)
