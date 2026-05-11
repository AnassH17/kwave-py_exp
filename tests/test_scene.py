import numpy as np
import pytest

from kwave_experiments.scene import Scene
from kwave_experiments.transmit import Transmit, pressure_pulse


def test_sensor_order_matches_probe_geometry():
    scene = Scene()
    x, z = scene.grid_axes()
    ix, iz = np.nonzero(scene.sensor_mask(x, z))
    np.testing.assert_allclose(x[ix], scene.probe_geometry()[:, 0], atol=1e-12)
    np.testing.assert_allclose(z[iz], 0.0)


def test_off_grid_probe_is_rejected():
    scene = Scene(element_pitch_m=0.00055)
    with pytest.raises(ValueError, match="grid sites"):
        scene.sensor_mask(*scene.grid_axes())


def test_pulse_has_finite_support_and_one_cycle_peak():
    frequency_hz = 1.5e6
    times = np.arange(-100, 301) / (100 * frequency_hz)
    pulse = pressure_pulse(times, frequency_hz)
    assert np.isfinite(pulse).all()
    assert np.all(pulse[times < 0] == 0)
    assert np.all(pulse[times > 2 / frequency_hz] == 0)
    assert times[np.argmax(pulse)] == pytest.approx(1 / frequency_hz)


def test_broadside_transmit_starts_all_elements_together():
    np.testing.assert_array_equal(Transmit().steering_delays(Scene()), 0.0)


def test_opposite_steering_angles_reverse_delay_ramp():
    scene = Scene()
    delays = Transmit((-7.0, 0.0, 7.0)).steering_delays(scene)
    assert np.all(np.diff(delays[0]) < 0)
    assert np.all(np.diff(delays[2]) > 0)
    np.testing.assert_allclose(delays[0], delays[2, ::-1], atol=1e-14)
    np.testing.assert_array_equal(delays.min(axis=1), 0.0)
