"""Save point-source pressure fields, receiver traces, and directivity plots."""

import json
from pathlib import Path
import re

import numpy as np

from .directivity import angular_amplitudes, directivity_metrics
from .point_sources import SourceCase, SourceField, simulate_source


def save_source_plot(path: Path, title: str, field: SourceField, peaks: np.ndarray) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 4), layout="constrained")
    FigureCanvasAgg(figure)
    spatial = figure.add_subplot(1, 2, 1)
    scale = abs(field.final_pressure).max()
    image = spatial.pcolormesh(
        field.x_m * 1e3, field.z_m * 1e3, field.final_pressure.T / scale,
        shading="nearest", cmap="RdBu_r", vmin=-1.0, vmax=1.0,
    )
    spatial.plot(field.receivers_m[:, 0] * 1e3, field.receivers_m[:, 1] * 1e3,
                 ".", color="0.35", markersize=3, label="Receiver ring")
    spatial.scatter(field.sources_m[:, 0] * 1e3, field.sources_m[:, 1] * 1e3,
                    c="#ffaf32", s=20, label="Source sites")
    spatial.set(
        title=f"Pressure at {field.times_s[-1] * 1e6:.2f} µs",
        xlabel="Lateral position (mm)", ylabel="Depth coordinate (mm)", aspect="equal",
    )
    spatial.invert_yaxis()
    spatial.legend(loc="upper right", fontsize=8)
    figure.colorbar(image, ax=spatial, label="Signed pressure / peak magnitude")

    angular = figure.add_subplot(1, 2, 2, projection="polar")
    angular.plot(np.r_[field.angles_rad, 2 * np.pi], np.r_[peaks, peaks[0]] / peaks.max())
    angular.set_theta_direction(-1)
    angular.set_ylim(0, 1.05)
    angular.set_title("Normalized angular wave amplitude")
    figure.suptitle(title)
    figure.savefig(path, dpi=150)


def run_sources(config: Path, output: Path) -> list[dict]:
    raw = json.loads(config.read_text(encoding="utf-8"))
    cases = [SourceCase(**case) for case in raw["cases"]]
    names = [case.name for case in cases]
    if not cases or len(set(names)) != len(names) or not all(
        re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) for name in names
    ):
        raise ValueError("Source cases require distinct lowercase names.")

    output.mkdir(parents=True, exist_ok=True)
    records = []
    for case in cases:
        field = simulate_source(case)
        peaks, gate = angular_amplitudes(field, case.frequency_hz)
        report = directivity_metrics(case, field, peaks, gate)
        folder = output / case.name
        folder.mkdir(exist_ok=True)
        np.savez_compressed(
            folder / "wavefield.npz", x_m=field.x_m, z_m=field.z_m, times_s=field.times_s,
            angles_rad=field.angles_rad, receivers_m=field.receivers_m, sources_m=field.sources_m,
            pressure=field.pressure, final_pressure=field.final_pressure, peak_envelope=peaks,
        )
        save_source_plot(folder / "wavefield.png", case.name.replace("_", " ").title(), field, peaks)
        (folder / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
        records.append(report)
    (output / "summary.json").write_text(
        json.dumps({"experiment": raw["title"], "cases": records}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return records
