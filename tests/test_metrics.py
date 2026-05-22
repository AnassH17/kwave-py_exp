import numpy as np
import pytest

from kwave_experiments.metrics import half_max_width, peak_sidelobe_db


def test_width_uses_contiguous_main_lobe():
    axis = np.arange(7, dtype=float)
    values = np.array([4.0, 0.0, 4.0, 6.0, 4.0, 0.0, 4.0])
    assert half_max_width(axis, values, peak=3) == pytest.approx(2.5)


def test_lateral_sidelobe_level_is_relative_to_main_peak():
    assert peak_sidelobe_db(np.array([0.0, 0.25, 0.0, 1.0, 0.0]), 3) == pytest.approx(-12.0412)
    assert peak_sidelobe_db(np.array([0.0, 1.0, 0.0]), 1) is None
