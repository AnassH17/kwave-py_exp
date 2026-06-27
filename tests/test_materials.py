import numpy as np
import pytest

from kwave_experiments.scene import Layer, Scene, Target


def test_nested_disks_override_the_wall_material_in_the_lumen():
    scene = Scene(targets=(
        Target(radius_m=0.0015, density_kg_m3=1100.0, sound_speed_m_s=1620.0, name="wall"),
        Target(radius_m=0.0008, density_kg_m3=1055.0, sound_speed_m_s=1570.0, name="lumen"),
    ))
    speed, density = scene.material_maps(np.array([0.0006, 0.0016, 0.003]), np.array([0.012, 0.02]))
    np.testing.assert_array_equal(speed[:, 0], [1570.0, 1620.0, 1540.0])
    np.testing.assert_array_equal(density[:, 0], [1055.0, 1100.0, 1000.0])


def test_curved_layer_follows_its_local_depth():
    scene = Scene(targets=(), layers=(Layer("curved", 0.009, 1470.0, 950.0, 25.0),))
    speed, density = scene.material_maps(np.array([0.0, 0.01]), np.array([0.008, 0.01, 0.02]))
    np.testing.assert_array_equal(speed, [[1540, 1470, 1470], [1540, 1540, 1470]])
    np.testing.assert_array_equal(density[:, -1], [950, 950])


def test_crossing_layers_are_rejected():
    scene = Scene(targets=(), layers=(
        Layer("top", 0.009, 1470, 950, 120),
        Layer("bottom", 0.010, 1570, 1050),
    ))
    with pytest.raises(ValueError, match="ordered"):
        scene.material_maps(*scene.grid_axes())


def test_interface_measurement_finds_nearby_peak_and_handles_cropped_depth():
    from kwave_experiments.interfaces import interface_metrics
    from kwave_experiments.reconstruction import Reconstruction

    scene = Scene(targets=(), layers=(
        Layer("top", 0.009, 1470, 950),
        Layer("deep", 0.020, 1570, 1050),
    ))
    image = Reconstruction(
        np.array([[0.1], [1.0], [0.2]]), np.array([0.0]), np.array([0.0085, 0.0091, 0.0095]),
    )
    first, deep = interface_metrics(image, scene)
    assert first["peak_depth_mm"] == pytest.approx(9.1)
    assert first["peak_relative_db"] == 0
    assert deep["peak_depth_mm"] is None
