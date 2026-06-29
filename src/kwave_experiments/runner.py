"""Run experiment cases and write acquisitions, images, and numeric results."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .acquisition import write_acquisition
from .config import Experiment
from .interfaces import interface_metrics
from .metrics import localization_metrics
from .noise import add_noise
from .plotting import save_image, save_material_maps
from .reconstruction import reconstruct
from .resolution import two_target_resolution
from .simulation import simulate
from .timing import measure_echo


def run_experiment(experiment: Experiment, output: Path) -> list[dict]:
    output.mkdir(parents=True, exist_ok=True)
    records = []
    simulation_cache = {}
    for case in experiment.cases:
        key = (case.scene, case.transmit)
        reused = key in simulation_cache
        if not reused:
            started = perf_counter()
            channels = simulate(case.scene, case.transmit)
            simulation_cache[key] = (channels, perf_counter() - started)
        clean_channels, simulation_s = simulation_cache[key]
        channels = clean_channels
        if case.snr_db is not None:
            channels = add_noise(clean_channels, case.snr_db, case.seed)

        case_output = output / case.name
        acquisition = case_output / "acquisition.hdf5"
        write_acquisition(channels, acquisition)
        started = perf_counter()
        image = reconstruct(acquisition, sound_speed_m_s=case.assumed_sound_speed_m_s)
        reconstruction_s = perf_counter() - started
        report = {
            "case": case.name,
            "grid_spacing_mm": case.scene.spacing_m * 1e3,
            "n_receivers": case.scene.n_elements,
            "angles_deg": list(case.transmit.angles_deg),
            "simulation_sound_speed_m_s": case.scene.sound_speed_m_s,
            "assumed_sound_speed_m_s": case.assumed_sound_speed_m_s or case.scene.sound_speed_m_s,
            "sampling_frequency_hz": channels.sampling_hz,
            "rf_snr_db": case.snr_db,
            "noise_seed": case.seed if case.snr_db is not None else None,
            "simulation_seconds": simulation_s,
            "simulation_reused": reused,
            "reconstruction_seconds": reconstruction_s,
        }
        if experiment.analyze_interfaces:
            report["interfaces"] = interface_metrics(image, case.scene)
            report["simulation_sound_speed_range_m_s"] = list(save_material_maps(case.scene, case_output))
            report["peak_scattered_pressure_pa"] = float(np.max(abs(channels.pressure)))
            report["peak_reconstructed_envelope"] = float(image.envelope.max())
        else:
            report.update(localization_metrics(image, case.scene.targets))
            if len(case.scene.targets) == 1:
                echo = measure_echo(clean_channels, case.scene.targets[0])
                report["echo_expected_us"] = echo.expected_s * 1e6
                report["echo_measured_us"] = echo.measured_s * 1e6
                report["echo_error_us"] = echo.error_s * 1e6
            elif len(case.scene.targets) == 2:
                report["resolution"] = two_target_resolution(image, case.scene.targets)
        np.savez_compressed(
            case_output / "envelope.npz", envelope=image.envelope, x_m=image.x_m, z_m=image.z_m,
        )
        save_image(
            image, case_output / "bmode.png",
            title=f"{experiment.title} — {case.name}", targets=case.scene.targets,
            structure=case.scene if experiment.analyze_interfaces else None,
        )
        (case_output / "metrics.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        records.append(report)

    summary = {"experiment": experiment.title, "cases": records}
    if experiment.compare_grid_spacing:
        summary["grid_refinement"] = compare_grids(records)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    return records


def compare_grids(records: list[dict]) -> dict:
    finest = min(records, key=lambda report: report["grid_spacing_mm"])
    comparisons = []
    for report in records:
        comparisons.append({
            "case": report["case"],
            "grid_spacing_mm": report["grid_spacing_mm"],
            "peak_distance_to_finest_mm": float(np.hypot(
                report["peak_x_mm"] - finest["peak_x_mm"],
                report["peak_z_mm"] - finest["peak_z_mm"],
            )),
            "echo_time_difference_to_finest_us": (
                report["echo_measured_us"] - finest["echo_measured_us"]
            ),
        })
    return {"reference_case": finest["case"], "comparisons": comparisons}
