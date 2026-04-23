import numpy as np
import pytest

from kwave_experiments.noise import add_noise
from kwave_experiments.scene import Scene
from kwave_experiments.simulation import ChannelData
from kwave_experiments.transmit import Transmit


def test_noise_meets_requested_snr_and_is_reproducible():
    clean = np.sin(np.arange(128) * 0.2).astype(np.float32).reshape(1, 128, 1)
    channels = ChannelData(clean, 30e6, Scene(n_elements=1), Transmit())
    first = add_noise(channels, snr_db=10.0, seed=2026)
    repeated = add_noise(channels, snr_db=10.0, seed=2026)
    other = add_noise(channels, snr_db=10.0, seed=2027)
    np.testing.assert_array_equal(first.pressure, repeated.pressure)
    assert not np.array_equal(first.pressure, other.pressure)
    delta = first.pressure - clean
    measured = 10 * np.log10(np.sum(clean ** 2) / np.sum(delta ** 2))
    assert measured == pytest.approx(10.0, abs=1e-5)
    np.testing.assert_array_equal(channels.pressure, clean)
