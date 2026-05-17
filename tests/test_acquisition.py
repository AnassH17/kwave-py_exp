import numpy as np
import pytest

from kwave_experiments.acquisition import write_acquisition
from kwave_experiments.scene import Scene
from kwave_experiments.simulation import ChannelData
from kwave_experiments.transmit import Transmit


def test_zea_round_trip_keeps_receiver_and_transmit_axes(tmp_path, monkeypatch):
    monkeypatch.setenv("KERAS_BACKEND", "jax")
    from zea import File

    scene = Scene(n_elements=5)
    transmit = Transmit((-7.0, 0.0, 7.0))
    pressure = np.arange(3 * 20 * 5, dtype=np.float32).reshape(3, 20, 5)
    path = tmp_path / "test.hdf5"
    write_acquisition(ChannelData(pressure, 40e6, scene, transmit), path)
    with File(path) as restored:
        np.testing.assert_array_equal(restored.data.raw_data[0, ..., 0], pressure)
        parameters = restored.load_parameters()
        assert parameters.sampling_frequency == pytest.approx(40e6)
        np.testing.assert_allclose(parameters.probe_geometry, scene.probe_geometry(), atol=1e-10)
        np.testing.assert_allclose(
            parameters.t0_delays, transmit.steering_delays(scene), atol=1e-12
        )
