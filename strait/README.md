<!-- Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE. -->

# Pakiputan Strait and the timing of the tsunami at Davao

The subsection “Six-grid nonlinear simulations and the GEBCO 2026 Pakiputan Strait error” asks why the Davao wave reaches the gauge early in the six-grid calculations. A controlled change to the depths between Davao City and Samal Island isolates the effect of the western passage. The earthquake displacement stays fixed. Opening the passage advances the first crest by 11.24 min, compared with 14.09 min for replacing the whole regional grid.

The map [fig_strait.pdf](../figures/fig_strait.pdf) shows the GEBCO pixels and the bridge survey on the same depth scale. The unit-source model places depths at pixel corners. At each corner the depth equals minus the mean elevation of the four neighbouring GEBCO 2026 pixels. The comparison covers all 184 interior corners of the two 9 × 24 extracts. A continuous chain of wet cells sharing edges connects the southern and northern edges in GEBCO 2025. The chain is broken in GEBCO 2026, for both pixels and model nodes.

## Commands and results

Run these commands in this directory with GNU Make, Python, NumPy, SciPy, pandas and Matplotlib. Select an interpreter with `make PYTHON=python3 figures`. The figure uses the shared [plotting style](../style/). The measurements use the [instrument filters](../unit-sources/instruments.py) and the [waveform comparison](../sources/comparison/compare_features.py).

| Command | Data required | Typical time and result |
| --- | --- | --- |
| `make figures` | Light | About 0.8 s with a warm font cache. Writes `../figures/fig_strait.pdf`. |
| `make tables` | Light | About 0.7 s. Prints the channel elevations, soundings, arrival times, delays and errors in `results/table_strait.txt`. |
| `make timing` | Light | About 0.9 s. Writes the complete measurements in `results/timing.csv`. |
| `make depths` | Depth grids from Zenodo | About 0.6 s. Recomputes and compares `nodes.csv`, `patch.csv` and `depths.csv` under `results/`. |
| `make reproduce` | Full archive | About 3–4 s. Runs all four commands and checks the nested and COMCOT records against the source files. |

The first crest here is the maximum of the unfiltered first packet after 29 min and up to 62 min. The first 2 cm arrival uses the earliest absolute change of at least 0.02 m from 18 min to just before 63 min. Both use the end of the initial displacement ramp as a reference, or the initial sample for COMCOT. The raw crest and the threshold crossing measure different features.

The waveform comparison removes local vertical displacement, samples the model on the observation clock and filters out the slowly varying level. The squared-error ratio is Σ(model − observed)² / Σobserved² on measured minutes. A ratio of one gives the error of predicting a zero wave. Both this ratio and the reported correlation use zero lag. The best delay maximizes correlation over whole-minute shifts up to 15 min either way. A positive value delays the model.

The two-grid controls and their six-grid companion at the same requested location use minutes 23–65 with an 80 min filter horizon. The comparison of the five six-grid models at the bay gauge uses minutes 23–80 with a 150 min horizon. The observed rise at 47.3 min precedes a gap from 48.3 through 52.3 min, so the record cannot locate a peak inside that interval.

## Files and units

| File | Contents | Units |
| --- | --- | --- |
| `data/pakiputan_strait.csv` | The same 216 pixel centres in each GEBCO release | Degrees east and north, elevation in m positive up |
| `data/nodes.csv` | Depth on the unit grid, with four-pixel means for 2026 and 2025 in `gebco2026_mean4_m` and `tile_mean4_m` | Degrees, depth in m positive down |
| `data/survey.csv`, `data/depths.csv` | All 15 July 2019 stations and bilinearly interpolated model depths at each | WGS84 degrees, m positive down |
| `data/patch.csv` | Original depth and both local substitutions at 304 SD02 nodes | Degrees, m positive down |
| `data/tide.csv` | The 38 rows for sensor `davo_ra2` in the [observed and predicted tidal extrema](../observations/) | Local time, height in m, observed minus predicted time in min |
| `../unit-sources/data/clock.csv` | Davao detided minute series and gaps | min after origin, m |
| `data/controls.npz` | Eight two-grid Davao records, first 80 min | m, s |
| `data/other_runs.npz` | Five six-grid bay records, two companion records and COMCOT | m, s |
| `depths.py`, `controls.py`, `pack_timing.py` | Depth comparison, case construction and reduction of gauge files | Degrees, m, s |
| `davao_timing.py`, `table_strait.py`, `fig_strait.py` | Timing measurements, table and map | min, m, dimensionless scores |

Each JAGURS case with name K has arrays `K_m`, `K_dt_s` and `K_depth_m` for raw sea level, step length and recorder depth. The first sample is at one time step. The two-grid requests use gauge 2 at 125.67292° E, 7.14792° N. Changing the full regional bathymetry changes its recorded depth from 19.25 to 65.015 m.

| Name in `controls.npz` | Bathymetry and forcing |
| --- | --- |
| `frozen` | Unit-source SD02 and the joint two-fault displacement including horizontal advection |
| `opening`, `half_open` | Same displacement with local BATNAS depths or half their positive values |
| `outer`, `outer04` | Entire BATNAS SD02, linear equations with 0.5 s and 0.4 s steps |
| `nonlinear` | Entire BATNAS SD02, nonlinear equations with a 0.4 s step |
| `vertical` | Entire BATNAS SD02 with the vertical displacement alone |
| `v2_unit` | Unit-source SD02 and USGS v2 |

The local replacement spans 125.625° to 125.700° E and 7.075° to 7.1375° N. Of the 304 changed nodes, 42 switch from dry to wet. Halving positive depths leaves the new shoreline in place. That calculation tests sensitivity to travel time. It does not reconstruct a surveyed channel.

In `other_runs.npz`, the cases `USGS_v2`, `double`, `KK_USGSGRID`, `long` and `long_north` each also contain `K_uplift_m`, the vertical displacement at the instrument. These 150 min records use the 50.646 m bay site. The two 80 min records `double_402` and `USGS_v2_402` sample the two-grid gauge request on the nested mesh at 66.23 m. The USGS v2 arrays `COMCOT_m` and `COMCOT_dt_s` start at zero time and cover 80 min.

<details>
<summary>Array names in the two Davao archives</summary>

| File | Elevation (m) | Time step (s) | Depth (m) | Instrument displacement (m) |
| --- | --- | --- | --- | --- |
| `controls.npz` | `frozen_m` | `frozen_dt_s` | `frozen_depth_m` |  |
| `controls.npz` | `opening_m` | `opening_dt_s` | `opening_depth_m` |  |
| `controls.npz` | `half_open_m` | `half_open_dt_s` | `half_open_depth_m` |  |
| `controls.npz` | `outer_m` | `outer_dt_s` | `outer_depth_m` |  |
| `controls.npz` | `outer04_m` | `outer04_dt_s` | `outer04_depth_m` |  |
| `controls.npz` | `nonlinear_m` | `nonlinear_dt_s` | `nonlinear_depth_m` |  |
| `controls.npz` | `vertical_m` | `vertical_dt_s` | `vertical_depth_m` |  |
| `controls.npz` | `v2_unit_m` | `v2_unit_dt_s` | `v2_unit_depth_m` |  |
| `other_runs.npz` | `USGS_v2_m` | `USGS_v2_dt_s` | `USGS_v2_depth_m` | `USGS_v2_uplift_m` |
| `other_runs.npz` | `double_m` | `double_dt_s` | `double_depth_m` | `double_uplift_m` |
| `other_runs.npz` | `KK_USGSGRID_m` | `KK_USGSGRID_dt_s` | `KK_USGSGRID_depth_m` | `KK_USGSGRID_uplift_m` |
| `other_runs.npz` | `long_m` | `long_dt_s` | `long_depth_m` | `long_uplift_m` |
| `other_runs.npz` | `long_north_m` | `long_north_dt_s` | `long_north_depth_m` | `long_north_uplift_m` |
| `other_runs.npz` | `double_402_m` | `double_402_dt_s` | `double_402_depth_m` |  |
| `other_runs.npz` | `USGS_v2_402_m` | `USGS_v2_402_dt_s` | `USGS_v2_402_depth_m` |  |
| `other_runs.npz` | `COMCOT_m` | `COMCOT_dt_s` |  |  |

</details>

The clock table gives the mean, median and sample standard deviation separately. The 38 offsets have mean +0.400 min, median +0.560 min and standard deviation 3.355 min. The paper summarizes the offset as +0.5 ± 3.4 min.

## Rebuilding the input and recordings

The optional solver commands require the full archive and the [JAMSTEC JAGURS V0704 setup](../model/), with Bash, `mpirun` and the `JAGURS` executable. The six-grid calculations are described in [sources](../sources/).

| Command | Calculation | Approximate time |
| --- | --- | --- |
| `make prepare` | Builds eight two-grid inputs in `runs/` using the original gauge requests. | 0.5 s |
| `make simulate` | Prepares and runs the eight controls one at a time on four MPI ranks. | About 1 h summed over the recorded cases |
| `make repack` | Reads `tgs000002` in each case, writes `results/controls.npz` and scores the new records. | 1.7 s |
| `python3 pack_timing.py` | Rebuilds `results/other_runs.npz` from `jagurs.zip`, `other_codes.zip` and vertical displacement grids in [sources](../sources/). | 1–2 s |

The command `python3 pack_timing.py --controls runs --check` compares fresh two-grid outputs with the recorded arrays in about 0.8 s. Once the [observation calculations](../observations/) have produced `predicted_tidal_extrema_clocks.csv`, the command `make tide` extracts the Davao rows and compares them with `data/tide.csv` in under 0.1 s.

## Sources

The two 15 arcsecond extracts come from the GEBCO Bathymetric Compilation Group's [GEBCO 2025](https://doi.org/10.5285/37C52E96-24EA-67CE-E063-7086ABC05F29) and [GEBCO 2026](https://doi.org/10.5285/4F68D5C7-45EB-F999-E063-7086ABC036FA). The Philippine Department of Public Works and Highways reports the survey in [Samal Island – Davao City Connector, Table 2.17, printed p. 192](https://eia.emb.gov.ph/wp-content/uploads/2020/09/IPIF1-SIDC-EIS.pdf#page=212). Indonesia's Geospatial Information Agency (BIG) provides BATNAS, averaged over 3 × 3 cells for SD02 and sampled at 5 arcseconds on SD05. The recording is from the IOC Sea Level Station Monitoring Facility. The simulations use the USGS finite-fault solution and the source models of Amin Rashidi and Denys Dutykh.
