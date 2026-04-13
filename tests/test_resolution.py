import numpy as np
import pytest

from kwave_experiments.reconstruction import Reconstruction
from kwave_experiments.resolution import two_target_resolution
from kwave_experiments.scene import Target


@pytest.mark.parametrize("separation_mm, resolved", [(0.8, False), (2.4, True)])
def test_two_target_measurement_distinguishes_merged_peaks(separation_mm, resolved):
    x_m = np.linspace(-0.004, 0.004, 81)
    z_m = np.array([0.012])
    half_separation = separation_mm / 2 * 1e-3
    targets = (Target(x_m=-half_separation), Target(x_m=half_separation))
    envelope = sum(np.exp(-0.5 * ((x_m - target.x_m) / 0.00055) ** 2) for target in targets)
    result = two_target_resolution(Reconstruction(envelope[None, :], x_m, z_m), targets)
    assert result["true_separation_mm"] == pytest.approx(separation_mm)
    assert result["resolved_at_3db"] is resolved
