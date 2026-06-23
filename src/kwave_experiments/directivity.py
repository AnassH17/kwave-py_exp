"""Measure gated angular amplitudes and opposite-side waveform polarity."""

import numpy as np
from scipy.signal import hilbert

from .point_sources import SourceCase, SourceField


def angular_amplitudes(field: SourceField, frequency_hz: float) -> tuple[np.ndarray, np.ndarray]:
    radius = np.linalg.norm(field.receivers_m, axis=1)
    center_time = radius / field.sound_speed_m_s + 1 / frequency_hz
    gate = abs(field.times_s[None, :] - center_time[:, None]) <= 1.5 / frequency_hz
    envelope = abs(hilbert(field.pressure, axis=-1))
    peak = np.where(gate, envelope, 0.0).max(axis=-1)
    if float(peak.max()) <= 0:
        raise ValueError("The receiver ring did not record a measurable wave.")
    return peak, gate


def directivity_metrics(case: SourceCase, field: SourceField, peak: np.ndarray, gate: np.ndarray) -> dict:
    quarter = field.angles_rad.size // 4
    first = quarter if case.dipole_axis == "z" else 0
    opposite = (first + 2 * quarter) % len(peak)
    perpendicular = (np.array([first + quarter, first + 3 * quarter]) % len(peak))
    shared_gate = gate[first] & gate[opposite]
    left = field.pressure[first, shared_gate]
    right = field.pressure[opposite, shared_gate]
    strength = float(np.linalg.norm(left) * np.linalg.norm(right))
    if strength <= 0:
        raise ValueError("The opposite axis receiver pair has no recorded signal.")
    on_axis = float(np.mean(peak[[first, opposite]]))
    return {
        "case": case.name,
        "dipole_axis": case.dipole_axis,
        "source_separation_mm": (
            0.0 if case.dipole_axis is None else float(np.linalg.norm(np.diff(field.sources_m, axis=0)) * 1e3)
        ),
        "frequency_hz": case.frequency_hz,
        "time_of_final_field_us": float(field.times_s[-1] * 1e6),
        "angular_amplitude_spread_db": float(
            20 * np.log10(float(peak.max()) / max(float(peak.min()), float(peak.max()) * 1e-12))
        ),
        "perpendicular_to_on_axis_db": float(
            20 * np.log10(max(float(peak[perpendicular].max()) / on_axis, 1e-12))
        ),
        "opposite_waveform_correlation": float(np.clip(np.dot(left, right) / strength, -1, 1)),
    }
