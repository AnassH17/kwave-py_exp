# k-Wave Python experiments

A collection of reproducible 2D pulse-echo experiments. k-Wave Python simulates
the RF channel data, and Zea reconstructs the echoes on a Cartesian image grid.
Known scatterer positions provide a reference for localization and resolution.

The first experiment uses a single target in a homogeneous background. Later
experiments vary target separation, RF noise, assumed sound speed, transmit
geometry, and the simulation grid spacing.

## Run the experiments

Use Python 3.11 or 3.12. The configured simulation and Zea reconstruction run on
CPU. A fresh k-Wave installation may download platform binaries on its first
import. Run the following from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m kwave_experiments run experiments/01_point_target/config.json
python -m kwave_experiments all
python -m pytest -q
```

The program writes results to `results/`. Use `--out` to choose another folder.
Every case saves a Zea `acquisition.hdf5`, a linear `envelope.npz` with axes in
metres, a relative-decibel `bmode.png`, and `metrics.json`. Each experiment has
a `summary.json` for comparisons across its cases.

To reconstruct a compatible RF file from another simulator on the same image grid:

```bash
python -m kwave_experiments reconstruct path/to/acquisition.hdf5 --out results/external.png
```

The reconstruction uses the first RF frame. Its metadata must describe the
sampling frequency, probe positions in metres, transmit delays in seconds, and
sound speed. See the [Zea HDF5 schema](https://zea.readthedocs.io/en/latest/data-acquisition.html).

## Experiment design

| Folder | Varied parameter | Measurements |
| --- | --- | --- |
| `01_point_target` | One density scatterer in a uniform background | Echo time, peak location, localization error, and point-spread width |
| `02_two_targets` | Axial and lateral separations | Matched peaks and the dip between them relative to the weaker peak |
| `03_noise` | Full-record RF SNR from 20 to −10 dB, with a clean control | Localization error, widths, and lateral sidelobe |
| `04_sound_speed` | Assumed reconstruction speed from 1450 to 1630 m/s | Peak depth and localization error |
| `05_probe_and_transmits` | Aperture size and angle count | Image widths, lateral sidelobe, and wall time |
| `06_grid_resolution` | Simulation spacing from 0.30 to 0.10 mm | Echo time and peak displacement relative to the finest grid |

The baseline uses 25 point elements at 0.60 mm pitch with a 1.5 MHz pressure
pulse. The circular target models a density contrast, with no change in local
sound speed. Each transmit is simulated twice, with and without the density
contrast. Subtracting these runs isolates the scattered field and removes the
direct transmit signal. The grid-refinement sweep samples the same physical
target on different grids, so the discretized target boundary can move.

Zea demodulates the RF, applies delay-and-sum beamforming, and computes the
linear envelope. Point-spread widths use half of the peak envelope amplitude.
Two-target resolution requires a dip of at least 3 dB between peaks matched to
the known positions on the relevant image cut. B-mode plots are normalized
per image, and wall times include Zea initialization or compilation where
applicable.

See the [reference CPU run](RESULTS.md) for measured values from the six experiments.
