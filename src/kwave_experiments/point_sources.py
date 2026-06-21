"""Time-varying monopoles and anti-phase pressure-source pairs."""

from dataclasses import dataclass

import numpy as np

from .simulation import solve_pressure, time_grid
from .transmit import pressure_pulse


@dataclass(frozen=True)
class SourceCase:
    name: str
    dipole_axis: str | None = None
    spacing_m: float = 0.0002
    frequency_hz: float = 1.0e6
    half_separation_cells: int = 1


@dataclass(frozen=True)
class SourceField:
    x_m: np.ndarray
    z_m: np.ndarray
    times_s: np.ndarray
    angles_rad: np.ndarray
    receivers_m: np.ndarray
    sources_m: np.ndarray
    pressure: np.ndarray
    final_pressure: np.ndarray
    sound_speed_m_s: float


def source_sites(case: SourceCase, center: int) -> tuple[np.ndarray, np.ndarray]:
    """Return grid sites in C order and their relative pressure drive."""
    if case.dipole_axis is None:
        return np.array([[center, center]]), np.array([1.0])
    if case.dipole_axis not in ("x", "z") or not 1 <= case.half_separation_cells < center:
        raise ValueError("A dipole needs axis 'x' or 'z' and two distinct in-grid sites.")
    locations = np.full((2, 2), center)
    axis = 0 if case.dipole_axis == "x" else 1
    locations[:, axis] += [-case.half_separation_cells, case.half_separation_cells]
    return locations, np.array([1.0, -1.0])


def simulate_source(case: SourceCase) -> SourceField:
    from kwave.kmedium import kWaveMedium
    from kwave.ksensor import kSensor
    from kwave.ksource import kSource

    center = 60
    ring_cells = 36
    shape = (2 * center + 1, 2 * center + 1)
    if not all(np.isfinite(value) and value > 0 for value in (case.spacing_m, case.frequency_hz)):
        raise ValueError("Source frequency and grid spacing must be positive and finite.")
    if case.half_separation_cells >= ring_cells:
        raise ValueError("The dipole must fit inside the receiver ring.")
    sound_speed = 1540.0
    radius = ring_cells * case.spacing_m
    duration = radius / sound_speed + 3.8 / case.frequency_hz
    grid, times, _ = time_grid(shape, case.spacing_m, 0.22, sound_speed, duration)
    coordinates = (np.arange(shape[0]) - center) * case.spacing_m

    sites, polarity = source_sites(case, center)
    source = kSource()
    source.p_mask = np.zeros(shape, dtype=bool)
    source.p_mask[tuple(sites.T)] = True
    source.p = polarity[:, None] * pressure_pulse(times, case.frequency_hz)

    angles = np.arange(72) * np.pi / 36
    unit_circle = np.column_stack((np.cos(angles), np.sin(angles)))
    indexes = center + np.rint(unit_circle * ring_cells).astype(int)
    flat = np.ravel_multi_index(tuple(indexes.T), shape)
    if np.unique(flat).size != angles.size:
        raise ValueError("Angular samples collide on the receiver grid.")
    receiver_mask = np.zeros(shape, dtype=bool)
    receiver_mask[tuple(indexes.T)] = True
    sensor = kSensor(mask=receiver_mask, record=["p", "p_final"])
    medium = kWaveMedium(sound_speed=sound_speed, density=1000.0)
    result = solve_pressure(grid, medium, source, sensor, case.spacing_m)

    # k-Wave returns a C-ordered mask. Restore the original angular ordering.
    pressure = result["p"][np.searchsorted(np.sort(flat), flat)]
    final = result["p_final"]
    if (
        pressure.shape != (angles.size, times.size) or final.shape != shape
        or not np.isfinite(pressure).all() or not np.isfinite(final).all()
    ):
        raise ValueError("k-Wave returned an invalid point-source recording.")
    return SourceField(
        coordinates, coordinates, times, angles, coordinates[indexes],
        coordinates[sites], pressure, final, sound_speed,
    )
