"""Generate reproducible additive noise at a target RF signal-to-noise ratio."""

from dataclasses import replace

import numpy as np

from .simulation import ChannelData


def add_noise(channels: ChannelData, snr_db: float, seed: int) -> ChannelData:
    """Scale white noise using full-record RMS over all transmits and channels."""
    signal = channels.pressure
    signal_rms = np.sqrt(np.mean(np.square(signal, dtype=np.float64)))
    if not np.isfinite(snr_db) or not np.isfinite(signal_rms) or signal_rms <= 0:
        raise ValueError("Noise injection requires finite SNR and nonzero finite signal power.")
    standard = np.random.default_rng(seed).standard_normal(signal.shape)
    noise_rms = np.sqrt(np.mean(standard ** 2))
    noise_scale = signal_rms * 10.0 ** (-snr_db / 20.0) / noise_rms
    return replace(channels, pressure=(signal + standard * noise_scale).astype(np.float32))
