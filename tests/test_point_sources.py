import numpy as np
import pytest

from kwave_experiments.directivity import angular_amplitudes, directivity_metrics
from kwave_experiments.point_sources import SourceCase, simulate_source, source_sites


@pytest.mark.parametrize("axis", ["x", "z"])
def test_dipole_sites_have_equal_and_opposite_drive(axis):
    sites, amplitudes = source_sites(SourceCase("test", axis), 60)
    np.testing.assert_array_equal(amplitudes, [1.0, -1.0])
    np.testing.assert_array_equal(sites.mean(axis=0), [60, 60])
    np.testing.assert_array_equal(sites[1] - sites[0], [2, 0] if axis == "x" else [0, 2])


@pytest.mark.parametrize("axis", [None, "x", "z"])
def test_cpu_source_directivity_matches_expected_symmetry(axis):
    case = SourceCase("test", axis)
    field = simulate_source(case)
    report = directivity_metrics(case, field, *angular_amplitudes(field, case.frequency_hz))
    if axis is None:
        assert report["angular_amplitude_spread_db"] < 0.5
        assert report["opposite_waveform_correlation"] > 0.99
    else:
        assert report["perpendicular_to_on_axis_db"] < -40
        assert report["opposite_waveform_correlation"] < -0.99
