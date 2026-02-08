"""Pressure pulse and transmit timing for the simulated linear array."""

from dataclasses import dataclass

import numpy as np

from .scene import Scene


@dataclass(frozen=True)
class Transmit:
    angles_deg: tuple[float, ...] = (0.0,)

    def steering_delays(self, scene: Scene) -> np.ndarray:
        angles = np.asarray(self.angles_deg)
        if not angles.size or not np.isfinite(angles).all() or np.any(abs(angles) >= 90):
            raise ValueError("Supply finite transmit angles strictly between -90 and 90 degrees.")
        x = scene.probe_geometry()[:, 0]
        delays = np.sin(np.deg2rad(angles[:, None])) * x[None, :] / scene.sound_speed_m_s
        return delays - delays.min(axis=1, keepdims=True)


def pressure_pulse(time_s: np.ndarray, frequency_hz: float) -> np.ndarray:
    """A Gaussian-windowed carrier with its envelope centered at one cycle."""
    cycles = time_s * frequency_hz - 1.0
    signal = np.cos(2.0 * np.pi * cycles) * np.exp(-0.5 * (cycles / 0.34) ** 2)
    return np.where((time_s >= 0.0) & (time_s <= 2.0 / frequency_hz), signal, 0.0)
