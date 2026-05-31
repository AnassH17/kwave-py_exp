# Reference CPU run

All 25 cases used Python 3.11, k-Wave Python 0.6.2, Zea 0.1.6, JAX 0.10.2,
NumPy 2.2.6, SciPy 1.15.3, and Matplotlib 3.10.9.

| Experiment | Observation |
| --- | --- |
| Point target | The target at (0.60, 12.00) mm reconstructed at (0.96, 12.00) mm, with 0.36 mm localization error. The measured echo was 16.257 µs versus 16.261 µs expected. |
| Two targets | The 0.8 mm lateral pair merged. The 1.6 mm and 3.2 mm lateral pairs and all three tested axial pairs passed the 3 dB dip criterion. |
| RF noise | Localization error was 0.36 mm in the clean, 20 dB, and 10 dB cases and 0.48 mm at 0 dB and −10 dB for the selected seed. |
| Sound speed | As the assumed speed rose from 1450 to 1630 m/s, the peak depth shifted from 11.28 to 12.72 mm. The target depth was 12.00 mm. |
| Aperture and angles | With broadside transmission, increasing the aperture from 9 to 25 elements reduced lateral FWHM from 3.29 to 2.10 mm. Three-angle compounding gave 2.05 mm under the same 25-element aperture. |
| Grid refinement | The four grid spacings produced echo times from 15.629 to 16.257 µs. The 0.15 mm peak was 0.12 mm from the 0.10 mm peak. Localization error relative to the known target varied non-monotonically with spacing. |

The run used one white-noise realization per SNR and a single synthetic probe
and target geometry. The reported resolution and localization values describe
this setup. Generated pressure records, plots, and per-case metrics are
reproducible with the commands in the [README](README.md).
