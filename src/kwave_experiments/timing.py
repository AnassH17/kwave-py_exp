"""Echo timing checks in the homogeneous-background model."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import hilbert

from .scene import Target
from .simulation import ChannelData


@dataclass(frozen=True)
class EchoTiming:
    expected_s: float
    measured_s: float

    @property
    def error_s(self) -> float:
        return self.measured_s - self.expected_s


def measure_echo(channels: ChannelData, target: Target) -> EchoTiming:
    """Compare the first transmit's center-channel echo with the geometric time."""
    scene = channels.scene
    probe = scene.probe_geometry()[:, [0, 2]]
    receiver = scene.n_elements // 2
    distance = np.linalg.norm(probe - [target.x_m, target.z_m], axis=1)
    travel_s = distance / scene.sound_speed_m_s
    tx_s = np.min(channels.transmit.steering_delays(scene)[0] + travel_s)
    expected_s = tx_s + travel_s[receiver] + 1.0 / scene.center_frequency_hz
    times = channels.times_s
    gate = abs(times - expected_s) <= 2.0 / scene.center_frequency_hz
    if not gate.any():
        raise ValueError("The expected echo is outside the simulated recording.")
    envelope = abs(hilbert(channels.pressure[0, :, receiver]))
    gated = np.flatnonzero(gate)
    echo_index = gated[np.argmax(envelope[gated])]
    if envelope[echo_index] <= np.finfo(np.float32).eps:
        raise ValueError("The expected echo gate contains no measurable signal.")
    return EchoTiming(float(expected_s), float(times[echo_index]))
