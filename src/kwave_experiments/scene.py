"""A 2D linear array and impedance targets in a homogeneous background."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Target:
    x_m: float = 0.0006
    z_m: float = 0.012
    radius_m: float = 0.00042
    density_kg_m3: float = 1150.0


@dataclass(frozen=True)
class Scene:
    targets: tuple[Target, ...] = (Target(),)
    spacing_m: float = 0.0002
    n_elements: int = 25
    element_pitch_m: float = 0.0006
    sound_speed_m_s: float = 1540.0
    background_density_kg_m3: float = 1000.0
    center_frequency_hz: float = 1.5e6
    duration_s: float = 34e-6
    cfl: float = 0.22

    def grid_axes(self) -> tuple[np.ndarray, np.ndarray]:
        """Return x and z axes in metres, with array elements on z = 0."""
        dx = self.spacing_m
        if dx <= 0 or self.n_elements <= 0 or not 0 < self.cfl <= 0.3:
            raise ValueError("Grid spacing, element count, or CFL is invalid.")
        if self.duration_s <= 0 or self.sound_speed_m_s <= 0 or self.center_frequency_hz <= 0:
            raise ValueError("Duration, sound speed, and center frequency must be positive.")
        x = np.arange(-round(0.0144 / dx), round(0.0144 / dx) + 1) * dx
        z = np.arange(-round(0.0048 / dx), round(0.0252 / dx) + 1) * dx
        return x, z

    def probe_geometry(self) -> np.ndarray:
        x = (np.arange(self.n_elements) - (self.n_elements - 1) / 2) * self.element_pitch_m
        return np.column_stack((x, np.zeros_like(x), np.zeros_like(x)))

    def sensor_mask(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Map probe elements to exact grid sites in k-Wave's C order."""
        element_x = self.probe_geometry()[:, 0]
        columns = np.rint((element_x - x[0]) / self.spacing_m).astype(int)
        if (
            columns.min() < 0
            or columns.max() >= x.size
            or np.any(np.diff(columns) <= 0)
            or not np.allclose(x[columns], element_x, atol=1e-10, rtol=0)
        ):
            raise ValueError("Probe elements must occupy distinct, ordered grid sites.")
        mask = np.zeros((x.size, z.size), dtype=bool)
        mask[columns, np.argmin(np.abs(z))] = True
        return mask

    def density_map(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        density = np.full((x.size, z.size), self.background_density_kg_m3)
        for target in self.targets:
            if (
                target.radius_m <= 0
                or target.density_kg_m3 <= 0
                or abs(target.x_m) + target.radius_m >= x[-1]
                or target.z_m <= target.radius_m
                or target.z_m + target.radius_m >= z[-1]
            ):
                raise ValueError(f"Target must be a positive-density disk inside the grid: {target}")
            disk = np.hypot(x[:, None] - target.x_m, z[None, :] - target.z_m) <= target.radius_m
            if not disk.any():
                raise ValueError(f"Target falls between grid points: {target}")
            density[disk] = target.density_kg_m3
        return density
