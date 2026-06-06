"""A 2D linear array, circular inclusions, and layered acoustic media."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Target:
    x_m: float = 0.0006
    z_m: float = 0.012
    radius_m: float = 0.00042
    density_kg_m3: float = 1150.0
    sound_speed_m_s: float | None = None
    name: str = "disk"


@dataclass(frozen=True)
class Layer:
    """Material below a planar or parabolic interface."""

    name: str
    depth_m: float
    sound_speed_m_s: float
    density_kg_m3: float
    curvature_m_inv: float = 0.0

    def depth_at(self, x_m: np.ndarray | float) -> np.ndarray:
        return self.depth_m + self.curvature_m_inv * np.square(x_m)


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
    layers: tuple[Layer, ...] = ()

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

    def material_maps(self, x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Build sound speed and density arrays in k-Wave's (x, z) order."""
        shape = (x.size, z.size)
        speed = np.full(shape, self.sound_speed_m_s, dtype=float)
        density = np.full(shape, self.background_density_kg_m3, dtype=float)
        if not np.isfinite(density[0, 0]) or density[0, 0] <= 0:
            raise ValueError("Background density must be finite and positive.")

        previous_depth = np.zeros(x.size)
        for layer in self.layers:
            depths = layer.depth_at(x)
            _validate_material(layer.name, layer.density_kg_m3, layer.sound_speed_m_s)
            if not np.all((depths > previous_depth) & (depths < z[-1])):
                raise ValueError(f"Layer interfaces must be ordered within the grid: {layer.name}")
            below = z[None, :] >= depths[:, None]
            speed[below] = layer.sound_speed_m_s
            density[below] = layer.density_kg_m3
            previous_depth = depths

        # Regions are applied in order. A smaller disk can form the lumen of a wall.
        for target in self.targets:
            _validate_material(target.name, target.density_kg_m3, target.sound_speed_m_s)
            if (
                target.radius_m <= 0
                or abs(target.x_m) + target.radius_m >= x[-1]
                or target.z_m <= target.radius_m
                or target.z_m + target.radius_m >= z[-1]
            ):
                raise ValueError(f"Target must be a positive-radius disk inside the grid: {target}")
            disk = np.hypot(x[:, None] - target.x_m, z[None, :] - target.z_m) <= target.radius_m
            if not disk.any():
                raise ValueError(f"Target falls between grid points: {target}")
            density[disk] = target.density_kg_m3
            if target.sound_speed_m_s is not None:
                speed[disk] = target.sound_speed_m_s
        return speed, density

    def density_map(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        return self.material_maps(x, z)[1]


def _validate_material(name: str, density: float, speed: float | None) -> None:
    values = (density,) if speed is None else (density, speed)
    if not all(np.isfinite(value) and value > 0 for value in values):
        raise ValueError(f"Invalid acoustic properties for {name!r}.")
