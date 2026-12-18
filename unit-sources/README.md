<!-- Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE. -->

# Reciprocal tsunami Green's functions over 186 unit sources

Can a gauge record distinguish uplift on the Sangihe ridge from uplift closer to the earthquake? The subsection “Reciprocal tsunami Green's functions over 186 unit sources” in “Testing southern rupture beneath the Sangihe ridge” compares two ways of predicting the same record. The direct calculation releases one Gaussian hump at a time. The reciprocal calculation releases a small pulse at the gauge and uses the resulting wave field to predict the arrivals from every hump.

For a fixed depth and a frictionless, non-rotating linear wave equation, interchanging source and receiver preserves the response when the spatial integral uses spherical area. The numerical test measures how closely finite pulses, moving bathymetry and nested grids obey that relation. The differences are small at the six inversion gauges and much larger at Kiamba and Maasim. The western gauges therefore enter the [direct comparison](../western/) separately.

## Reproducing the comparison

Run these commands here with GNU Make and Python with NumPy, SciPy and pandas. The case builder uses Python 3.12 or later. The times are approximate elapsed times on one CPU core. Use `make PYTHON=python3 tables` to select the interpreter explicitly.

| Command | Data required | Typical time and result |
| --- | --- | --- |
| `make tables` | Light | About 0.7 s. Prints and writes `results/table_reciprocity.txt` and `results/table_limits.txt`. |
| `make figures` | Light | This subsection has no separate figure. The surface inversions are in [geodesy](../geodesy/). |
| `make check` or `python3 reciprocity.py` | Three response files from Zenodo | About 0.7 s. Recomputes all nine comparisons, prints both direct samplings and writes `results/reciprocity.csv`. |
| `make cases` | Both depth grids from Zenodo | About 6–9 s. Builds all 195 cases in temporary storage and checks the Gaussian fields, wet masks and pulse volumes. |
| `make reproduce` | Full archive | About 8–12 s. Runs the tables, response and field checks, rebuilds the observation clock with `instruments.py` and runs the dislocation example in `okada85.py`. |

The relative RMS error in per cent is 100 ‖r − f‖₂ / ‖f‖₂, where f and r contain every retained direct and reciprocal sample for one gauge, pooled across all 186 units. The correlation is Pearson's coefficient on the same arrays. The table separates computed values from percentages quoted in the paper. At Davao and Bitung the native records give 1.45034% and 1.05130%, respectively, compared with 1.4% and 1.0% in the text. The minimum correlation among the six inversion gauges exceeds 0.998. Interpolation from five-second records changes the comparison slightly.

## Source geometry and response files

The source centred at (λ₀, φ₀) raises the sea surface by exp(−(E² + N²)/a²) metres. The local distances in kilometres are E = 111.195 (λ − λ₀) cos φ₀ and N = 111.195 (φ − φ₀), with coordinate differences in degrees. The radius a and nominal spacing are both 12 km. The direct fields vanish beyond 2.5° in either coordinate. Their centres span 124.5000° to 125.8007° E and 4.4000° to 6.2346° N.

The reciprocal pulse peaks at 1 mm and vanishes on land. Its radius is 0.32 grid spacings for labels beginning with p and 1.5 spacings for labels beginning with g. The prediction sums the product of the pulse wave field and the initial elevation over wet cells, weighted by cell area and divided by the pulse volume on the receiver grid. The Earth radius is 6371 km. The integration covers 124.3° to 126° E and 4.2° to 6.5° N on SD02. The separable Gaussian allows successive sums along longitude and latitude.

| File | Contents | Units |
| --- | --- | --- |
| `data/units.csv` | Source identifiers, centre longitude and latitude, radius | Degrees east and north, km |
| `data/gauges.csv` | Requested gauges, grid names and nominal depths | Degrees east and north, m |
| `data/receivers.csv` | Actual receiver nodes, pulse geometry, wet volume and local vertical motion of the land-constrained fault pair | Zero-based row from south and column from west, m, grid spacings, m³ |
| `data/tsun.par` | Two-grid JAGURS parameters, linear flags in the generated grid list, seabed deformation enabled | Seconds for time |
| `../model/grids/bathy.SD01.grd`, `data/bathy.SD02.grd` | Outer grid and the specific unit-source inner grid, both in Zenodo | Depth positive down, m, 45 and 15 arcseconds |
| `data/units_5s.npz` | Complete direct records for 186 units and 19 gauges, in Zenodo | m, s |
| `data/direct_samples.npz` | Direct records at the exact comparison times, in Zenodo | m, min or s |
| `data/reciprocal.npz` | Reciprocal predictions at nine gauges, in Zenodo | m, s |
| `data/clock.csv` | Detided levels and usable-sample flags from [observations](../observations/data/sea_level/) | m, min from origin |
| `data/agreement.csv` | Sample counts, relative RMS errors, correlations and separate article percentages | Ratios, per cent in `article_pct` only |
| `data/controls.npz` | Full fault-source records for projection, amplitude and harbour tests | m, min or s |
| `units.py`, `drive_units.py`, `check_cases.py` | Fields, JAGURS inputs and numerical checks | Degrees, km, m |
| `pack_units.py`, `contract.py`, `pack_controls.py` | Gauge records, reciprocal integrals and sensitivity records | m |
| `instruments.py`, `reciprocity.py`, `table_reciprocity.py`, `table_limits.py` | Observation times, filtering, comparisons and printed tables | min, m, ratios or per cent |
| `okada85.py` | Ancillary rectangular dislocation calculation, independent of the Gaussian humps | Consistent length units |

In `units_5s.npz`, the array `eta` has axes (unit, gauge, time) and shape (186, 19, 1801). The array `time` runs from 0 to 9000 s in steps of 5 s. The zero-time slot contains the first recorded half-second value. The arrays `unit_id`, `unit_lon`, `unit_lat`, `unit_radius_km`, `gauge_id`, `gauge_name`, `gauge_lon`, `gauge_lat` and `gauge_depth_m` identify the axes. The depths come from the solver's gauge headers and can differ from the requested depths. Gauge identifiers are not consecutive.

In `direct_samples.npz`, the arrays `unit_id` and `gauge_id` index the runs and the nine receivers. The first six receivers have `minute_m` of shape (186, 6, 150) on `time_min` from 0.3 to 149.3 min. The last three have `west_m` of shape (186, 3, 300) on `west_time_s` from 30 to 9000 s in steps of 30 s. The archive `reciprocal.npz` contains `eta_m` of shape (186, 9, 300), `unit_id`, `gauge_id`, `label` and `time_s` on the same 30 s grid.

## Matching the instruments

The direct comparison samples come from the half-second records before filtering. Reciprocal samples use windowed sinc interpolation with cubic interpolation at the ends. Both calculations apply a 0.94692 min delay at DART 52405 and 180 min of pre-event rest. Coastal records lose a Gaussian-weighted mean with standard deviation 37 min, allowing for gaps. The DART filter removes the 140 min background, bridges shaking intervals and applies a 6 min low-pass filter. Only measured minutes enter the comparison.

| Gauge | Window after origin (min) | Retained samples per unit |
| --- | --- | --- |
| Talengen | 21–110 | 83 |
| Davao | 23–50 | 25 |
| Bitung and Kema | 47–110 | 58 each |
| DART 52405 | 85–110 | 24 |
| Malakal | 95–150 | 45 |

The western comparisons at Kiamba, Kalamansig and Maasim use all 300 unfiltered half-minute samples. Their errors have a different time window and bandwidth from the inversion-gauge errors.

In `controls.npz`, the arrays `gauge_id` and `receiver_m` give the receiver order and vertical displacement for DART, Talengen and Malakal. Each of `pair_m`, `projection_m`, `fine_m` and `small_m` contains three direct records on the 150 times in `minute`. They represent the fault pair, its 12 km and 6 km Gaussian projections, and the 12 km projection scaled by 10⁻⁴. The two reciprocal predictions `rec_pair_m` and `rec_projection_m` are on the 300 times in `time_s`. The small-amplitude test compares the rescaled **12 km projection** with its reciprocal prediction.

The remaining arrays `v2_outer_m`, `kk_outer_m`, `v2_inside_m`, `kk_inside_m` and `v2_bay_m` hold Talengen elevations on `time_s`. They compare the 28 m two-grid point with the 6.35 m nested harbour point and, for USGS v2, the outer location sampled on the nested mesh. The nested USGS v2 and KK sensitivity records come from six-grid nonlinear and five-grid linear calculations, respectively. The transfer test fits thirteen causal half-minute weights on one source and applies them to the other. The table also compares the deepest troughs between 88 and 99 min.

## Rebuilding the simulations

The normal reproduction commands use recorded responses. For new runs, use the [model instructions](../model/) for JAMSTEC JAGURS V0704, set `JAGURS` to the executable and provide Bash and `mpirun`. The driver launches one case at a time on four MPI ranks. It skips a completed case after checking the last sample of every gauge and, for reciprocal cases, the presence of all 300 SD02 fields. Allow tens of gigabytes for the full output.

| Command | Calculation and output | Approximate time |
| --- | --- | --- |
| `make prepare` | Writes both sets of inputs in `runs/` without launching the solver. Use `python3 drive_units.py 1` for the first source alone. | 5 s |
| `make direct` | Runs 186 cases in `runs/u001` through `runs/u186`, with a 0.5 s step and a 1 s ramp. | 29 h summed over the recorded runs |
| `make reciprocal` | Runs nine cases in folders named by receiver label, saving fields every 30 s. | 1.4 h summed over the recorded runs |
| `make pack` | Reads all 3534 direct gauge files and writes both direct archives to `results/`. | 17 s |
| `make contract` | Integrates the SD02 fields and writes `results/reciprocal.npz`. | About 5 s from cropped arrays, plus full-grid input time |
| `make repack` | Runs both reductions and the comparison on the new archives. | Sum of the two reductions plus about 0.7 s |

For pre-cut fields, `python3 contract.py --crops crops` reads one file per receiver, such as `crops/p01.npy`, of shape (300, 553, 409) in increasing time, latitude and longitude, with land set to zero. The separate full-source control runs are represented here by their comparison samples. Given the original case outputs, `python3 pack_controls.py --runs runs --crops crops` rebuilds `results/controls.npz` in about 0.8 s. It reads `direct_pair`, `direct_projection`, `direct_fine`, `direct_small`, `direct_v2`, `direct_kk`, `nested_v2` and `nested_kk` below `runs/`. Omit `--crops` to use raw fields in the receiver folders.

## Sources

Amin Rashidi supplied the source lattice and seafloor generator. Denys Dutykh and Amin Rashidi used JAMSTEC JAGURS V0704 with the GEBCO Bathymetric Compilation Group's [GEBCO 2025](https://doi.org/10.5285/37C52E96-24EA-67CE-E063-7086ABC05F29) outer grid and [GEBCO 2026](https://doi.org/10.5285/4F68D5C7-45EB-F999-E063-7086ABC036FA) unit-source SD02. The [strait comparison](../strait/) explains why the latter differs from the six-grid bathymetry. The records come from the IOC Sea Level Station Monitoring Facility and NOAA's National Data Buoy Center. The harbour comparisons use USGS v2 and Rashidi's Kikuchi–Kanamori solution on the USGS plane. The ancillary dislocation example follows [Okada (1985), Table 2](https://doi.org/10.1785/bssa0750041135).
