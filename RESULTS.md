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

## June extension

The additional CPU run completed 11 cases using the same k-Wave and Zea
versions. Eight cases simulated pulse echoes from structures and three
simulated waves emitted by standalone sources.

| Experiment | Observation |
| --- | --- |
| Circular scatterers | At 0.30 mm grid spacing, disk radii of 0.30, 0.60, and 1.20 mm produced peak scattered pressures of 5.88, 4.43, and 7.77 mPa. Reducing the density of the 0.60 mm disk from 1150 to 1040 kg/m³ lowered its peak from 4.43 to 1.23 mPa. The three-disk image includes separate overlays and nearby echo measurements for each disk. |
| Tissue phantoms | In the cyst case, the front and back boundaries at 12.30 and 15.90 mm had nearby vertical-cut peaks at 12.60 and 15.72 mm. The fascia and muscle search windows shared a peak at 10.80 mm. The narrow vessel wall windows also shared peaks with the adjacent lumen. |
| Point sources | Monopole peak amplitudes varied by 0.106 dB around the ring, with opposite receivers in phase. Both 0.40 mm dipoles reversed polarity across the source and produced perpendicular nulls at the numerical reporting floor. |

The scatterer numbers are for a fixed synthetic drive and grid. The tissue
phantoms are idealized cross-sections with prescribed acoustic properties. The
local peak measurements use the interface windows described in the [README](README.md#circular-scatterers-tissue-phantoms-and-point-sources).
