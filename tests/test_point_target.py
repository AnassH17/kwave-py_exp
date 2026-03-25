from pathlib import Path

import numpy as np

from kwave_experiments.config import load_experiment
from kwave_experiments.runner import run_experiment


def test_point_target_reconstructs_near_ground_truth(tmp_path, monkeypatch):
    monkeypatch.setenv("KERAS_BACKEND", "jax")
    root = Path(__file__).resolve().parents[1]
    config = root / "experiments" / "01_point_target" / "config.json"
    records = run_experiment(load_experiment(config), tmp_path)
    assert len(records) == 1
    measured = records[0]
    assert abs(measured["echo_error_us"]) < 0.20
    assert measured["error_to_nearest_target_mm"] < 0.70
    assert measured["lateral_fwhm_mm"] > 0
    assert measured["axial_fwhm_mm"] > 0

    with np.load(tmp_path / "baseline" / "envelope.npz") as saved:
        assert saved["envelope"].shape == (saved["z_m"].size, saved["x_m"].size)
    assert (tmp_path / "baseline" / "bmode.png").stat().st_size > 0
