import numpy as np

from kwave_experiments.acquisition import write_acquisition
from kwave_experiments.reconstruction import reconstruct
from kwave_experiments.scene import Scene
from kwave_experiments.simulation import simulate
from kwave_experiments.transmit import Transmit


def test_assumed_sound_speed_changes_peak_depth(tmp_path, monkeypatch):
    monkeypatch.setenv("KERAS_BACKEND", "jax")
    path = tmp_path / "scattered.hdf5"
    write_acquisition(simulate(Scene(), Transmit()), path)
    peak_depths = []
    for speed in (1450.0, 1540.0, 1630.0):
        image = reconstruct(path, sound_speed_m_s=speed)
        iz, _ = np.unravel_index(image.envelope.argmax(), image.envelope.shape)
        peak_depths.append(image.z_m[iz])
    assert peak_depths[0] < peak_depths[1] < peak_depths[2]
