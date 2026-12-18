<!-- Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
Author: Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE. -->
# Earthquake sources and tsunami waveforms

How much of the observed tsunami can each earthquake model explain? A single correlation over four hours gives a large weight to late oscillations in harbours and basins. Comparing the first few waves at their observed times separates errors in the incident wave from some of the effects of local bathymetry. The same earthquake also provides a test of the propagation codes.

This folder covers the earthquake solutions and source table in “Tectonic setting, earthquake solutions and numerical setup”, “Re-evaluation of earlier sources and tsunami codes”, and the nonlinear tests in “Testing southern rupture beneath the Sangihe ridge”. It includes the calculations for “Seabed displacement verification, horizontal advection and Kajiura filtering” and “Comparison of USGS v2 across JAGURS, COMCOT and GeoClaw” in the Supporting Information. The [model folder](../model/README.md) contains the propagation grids, gauge positions and instructions for running JAGURS.

## Reproduce the tables and figures

Run the commands in this folder. The figure and table scripts work from any directory and use only the small files in the repository. The reductions and elastic calculations use the full Zenodo distribution. The timings below refer to a single CPU thread and are indicative. Set the interpreter with `make tables PYTHON=python3`. The Python calculations use NumPy, SciPy, pandas and Matplotlib, with Pyrocko for elastic displacements. The independent triangular dislocation calculation additionally uses `cutde` with its C++ backend.

| Command | Result | Elapsed time |
| --- | --- | --- |
| `make tables` | Run `table_sources.py` and `table_waves.py`, print the tables and save `results/table_sources.txt`, `table_threesources.txt` and `table_finalrecords.txt` | About 1 s |
| `python3 fig_threesources.py` | Write `../figures/fig_threesources.pdf` from the four earlier sources | 0.8 to 9 s |
| `python3 fig_final.py` | Write `../figures/fig_final.pdf` from the nonlinear joint models and two reference sources | 0.8 to 5 s |
| `python3 fig_S1_codes.py` | Write `../figures/fig_S1_codes.pdf` from three propagation codes | 1 to 6 s |
| `make figures` | Draw all three figures | About 3 to 20 s |
| `make earthquake` | Read catalogue solutions, count aftershocks and write `results/earthquake_solutions.csv` | Under 0.1 s |
| `make comparison` | Read JAGURS gauges, process the observations, verify 300 recorded height and time pairs and write the two waveform archives | About 4 s |
| `make features` | Run `comparison/compare_features.py` directly on all three groups of archived simulations and write `results/features_*.csv` | About 4 s |
| `make codes` | Compare 70 series at 12 locations and write two curve archives and two CSV files | About 3 s |
| `make scores` | Evaluate the nonlinear runs on the time windows used in the joint inversions | About 3 s |
| `make lags` | Compare the DART filters, repeat the original lag search, correct its sampling and separate the first cycles | About 2 s |
| `make peak` | Locate the narrow uplift maximum in the KK all-data solution on the two outer grids | About 2 s |
| `make reproduce` | Repeat the catalogue, gauge, lag and peak calculations, then print the tables and draw the figures | About 14 to 35 s |
| `make grids` | Rebuild and check 78 displacement grids from the early deformation maps and the joint slip models | About 1 min |
| `make v2` | Rebuild and check all six USGS v2 displacement grids directly from the finite-fault solution | About 7 min |
| `make elastic` | Compare rectangular and triangular dislocations for all four earlier models, test depth conventions, slope advection and filtering | About 19 min |
| `make seabed` | Run all three grid and elasticity calculations and the peak calculation | About 27 min |

The default reproduction starts from recorded gauge series. The more expensive seabed calculations and new propagation runs have separate commands. The static and kinematic COMCOT and adaptive GeoClaw records are supplied as outputs of those codes. Their original solver installations and case generators are outside this distribution.

## Earthquake solutions and scalar moments

The [USGS event us7000srb1](https://earthquake.usgs.gov/earthquakes/eventpage/us7000srb1) has a hypocentral origin of 7 June 2026 at 23:37:41.970 UTC. Times in the main comparison are measured from 23:37:42 UTC. The USGS W-phase centroid lies at 35.5 km depth and the [Global CMT](https://www.globalcmt.org/CMTfiles.html) centroid at 44 km. The USGS Mwc and Mwb products are separate solutions at 42 and 57 km. The individual finite-fault files retain their own event headers.

| Path | Data and units |
| --- | --- |
| `catalogue/us7000srb1.json` | Hypocentre and selected USGS moment-tensor fields, event time in Unix milliseconds, derived times in UTC, depths in km, angles in degrees and moments in N m |
| `catalogue/C202606072337A.ndk` | The main shock in the June 2026 Global CMT catalogue, with moments in the NDK dyne cm convention |
| `earthquake.py` | Read the two catalogues and count events in `../observations/data/aftershocks.csv` |
| `early/USGS_v1`, `early/USGS_v2` | USGS `complete_inversion.fsp` subfaults and `surface_deformation.disp` horizontal and vertical movements in m |
| `early/KK_USGSGRID`, `early/KK_BEST`, `early/KK_S4` | The KK slip distributions on the USGS plane, the preferred plane and the preferred plane with regional data |
| `early/geometry_search*.csv`, `early/*compare_static_models.csv` | Trial strike and dip in degrees, geometry in km, slip and radar offsets in m, GNSS vectors in mm and dimensionless fits |
| `extended/` | The four continued-plane inversions, with subfault centres in degrees, depths and dimensions in km and slip in m |
| `land/slip.csv` | The two-fault land solution, 66 patches |
| `joint_two_faults/` | An earlier four-station two-fault model with 20 patches, its slip table and full-precision `parameters.csv` for the displacement calculation |
| `final/double`, `final/bend` | The joint two-fault and bent shallow-sheet models, 69 patches each |
| `final/long`, `final/long_north` | The continued-plane and north-only joint models, 345 patches each |
| `rigidity.csv` | Layer boundaries in km below sea level, speeds in km/s, density in g/cm³ and shear modulus in GPa |
| `results/moments.csv` | Patch count, minimum edge and centre latitudes in degrees, total and southern scalar moments in 10²⁰ N m, and southern share in per cent |

The aftershock sample comprises 279 events of magnitude ⩾ 4 in a 200 km radius over two weeks. The latitude bands north of 5.4° N, between 5.0° and 5.4° N, and south of 5.0° N contain 106, 102 and 71 events. The full sample spans 4.1319° to 5.9040° N and 124.2824° to 126.5810° E. The narrower rectangle 4.6° to 5.8° N and 125.0° to 125.5° E contains 201 of them.

The two USGS solutions come from the [west-dipping finite fault](https://earthquake.usgs.gov/product/finite-fault/us7000srb1_1/us/1780887119606/complete_inversion.fsp) and the [east-dipping finite fault](https://earthquake.usgs.gov/product/finite-fault/us7000srb1_2/us/1780945034025/complete_inversion.fsp). Their surface displacement grids are the accompanying [v1](https://earthquake.usgs.gov/product/finite-fault/us7000srb1_1/us/1780887119606/surface_deformation.disp) and [v2](https://earthquake.usgs.gov/product/finite-fault/us7000srb1_2/us/1780945034025/surface_deformation.disp) products. The numerical rows are unchanged. The distributed copies omit the contact line in each finite-fault header.

Amin Rashidi supplied the KK solutions based on [Kikuchi and Kanamori](https://doi.org/10.1785/bssa0810062335), the extended seismic inversions, the earlier deformation maps and the COMCOT and GeoClaw records. The [seismic](../seismic/) and [geodesy](../geodesy/) folders describe the inverse problems. The final model in `double` combines the 161°/45° and 330°/60° planes. The older `joint_two_faults` model has a 345°/40° shallow plane and is kept separately. The four final models contain `slip.csv` with centre longitude and latitude in degrees, depth, length and width in km, patch area in km², angles in degrees and slip in m. The column `rake0` gives the central rake and `rake` the fitted direction. The columns `minus_m` and `plus_m` give the two slip components in the prescribed rake basis.

The scalar moment calculation uses the same depth-dependent rigidity μ = ρVₛ² for every source. The elastic profile combines [CRUST1.0](https://meetingorganizer.copernicus.org/EGU2013/EGU2013-2658.pdf) with [ak135](https://doi.org/10.1111/j.1365-246x.1995.tb03540.x) and its associated density profile. The script clips each rectangular patch in along-strike and down-dip coordinates at every layer boundary and at latitude 5° N. Multiplication of each fragment's area by its rigidity and slip gives its contribution to M₀. This accounts for patches straddling the latitude cut. The R2 calculation uses `slip_nnls_m` in `abic_R2_long.csv` and the geometry in `subfaults_long_plane.csv`. The depth below sea level is `depth_sl_km` in the extended models.

The source table expands repeated geometries and reports edges directly from the coordinates. The continued plane has its southernmost centre at 4.547° N and edge at 4.51035° N. The southern edges of the land, joint and bent two-fault meshes are respectively 4.429°, 4.424° and 4.347° N. The north-only solution retains the entire mesh with zero slip on its southern part. The recomputed moments differ from the individual inversion headers because the rigidity convention is common to all fourteen rows.

## Seabed displacement

A positive displacement lifts the seabed. With depth h positive down, the combined static field is the vertical displacement plus the scalar product of horizontal displacement and the gradient of h. The vertical field alone supplies the motion of a coastal benchmark. The 0.8 s rise is imposed in JAGURS. A constant-depth transfer function 1/cosh(H|k|) is evaluated separately as a measure of attenuation, with H the representative water depth and k the horizontal wave vector.

| Path | Contents and units |
| --- | --- |
| `early/*/uplift.dtt3` | The four earlier 1′ deformation maps, longitude and latitude in degrees, two time slices in s and uplift in m |
| `early/*/disp.multrupt/`, `joint_two_faults/disp.multrupt/` | Static displacement on the six JAGURS grids, in m positive up |
| `final/*/combined/disp.multrupt/`, `final/*/vertical/disp.multrupt/` | Combined forcing and vertical-only control on every grid, in m positive up |
| `seabed/displacement.py` | Dislocation geometry, projection, grid reading, slope and Fourier calculations |
| `seabed/joint_grids.py` | Bilinear resampling of the four early maps and elastic calculations for the earlier and final joint models |
| `seabed/usgs_v2.py` | Vertical motion from the east-dipping 6 km × 6 km USGS patches |
| `seabed/elastic_grids.py`, `seabed/peak.py` | Independent dislocation tests and a direct evaluation near the KK all-data peak |
| `results/seabed/` | Solver differences, alternative depth and angle conventions, interpolation, uplift, slope and filter effects in m, dimensionless ratios and peak spans in km |

The four earlier maps have 301 × 331 nodes. Bilinear interpolation uses zero outside their footprint. The USGS v2 calculation evaluates the rectangular solution directly from 123.4° to 127° E and 3.6° to 7.6° N and sets the exterior to zero. The joint models use cubic interpolation of the three elastic components from a variable-spacing lattice, with direct checks at off-lattice receivers. Each nest supplies its own depth gradients. All displacements are stored as single-precision GMT netCDF grids on the nodes described in [model](../model/README.md).

The commands `python3 seabed/joint_grids.py --case double` and `python3 seabed/usgs_v2.py --grid 2` select one model or nest. The default destinations are `results/grids/` and `results/USGS_v2/disp.multrupt/`. Both commands accept `--out` and compare calculated values with the archived grids. To propagate a new combined field use `python3 ../model/build_case.py double --disp-dir results/grids/double/combined/disp.multrupt --out ../model/runs/double_new` followed by `bash ../model/run_case.sh ../model/runs/double_new`.

The rectangular calculation uses [Okada's half-space solution](https://doi.org/10.1785/bssa0750041135) in Pyrocko. The independent calculation divides every rectangle into two triangles and uses the [Nikkhoo and Walter solution](https://doi.org/10.1093/gji/ggv035) in `cutde`, with Poisson ratio 0.25 in both cases. The direct solver comparison is made on the elastic evaluation lattice and at additional native grid nodes. Interpolation errors are tabulated separately. To check just one source use `python3 seabed/elastic_grids.py --case KK_S4`. The full four-source run takes about 45, 31, 561 and 481 s for USGS v1, KK on the USGS plane, KK best plane and KK all data respectively.

The four root-mean-square differences from the 1′ maps are 0.0029, 0.0121, 0.0149 and 0.0170 mm. The narrow peak in KK all data reaches 1.509 m at 125.579° E, 5.629° N in 1,949 m of water. The connected nodes above three quarters of this peak span 15.29 km north to south and 5.53 km east to west on SD02. Over wet stencils with slope ⩽ 1/3 the [horizontal contribution of Tanioka and Satake](https://doi.org/10.1029/96GL00736) reaches 15.5 per cent of the vertical peak. The attenuation calculation follows Kajiura, *The leading wave of a tsunami* (1963, p. 542). The mean wet depth in the outer-grid source box is about 3,120 m. The filter changes the vertical field by up to 21.7 per cent of the peak at this depth and 8.1 per cent at half the depth. A constant and a single sinusoid test the filter independently.

## Compare sea levels wave by wave

The reference records come from the [IOC Sea Level Station Monitoring Facility](https://www.ioc-sealevelmonitoring.org/) and [NOAA NDBC station 52405](https://www.ndbc.noaa.gov/station_page.php?station=52405). The regional bulletin and run-up data are from [BMKG](https://rtsp.bmkg.go.id/publicdetail.php?eventid=20260608014900) and [NOAA NCEI](https://www.ngdc.noaa.gov/hazel/view/hazards/tsunami/event-more-info/6173). The [observations folder](../observations/) provides the longer coastal series used for the early curves and the joint inversion windows.

| Path | Contents and units |
| --- | --- |
| `comparison/records/tidegauges/` | Raw and detided observations in m, time in min, station inventory and bulletin data |
| `comparison/records/dart/` | Raw water-column height in m, UTC date and time, and residuals in m or cm as indicated by each header |
| `comparison/records/geoclaw/gauges.csv` | Requested and selected locations in degrees, elevations in m and offsets in km |
| `comparison/tide_constants.csv`, `comparison/instrument_uplift.csv` | Harmonic periods in min, coefficients and vertical benchmark displacements in m |
| `comparison/jagurs.zip` | The 366 native gauge files from ten runs, with time in s, elevation in m and fluxes per unit width in m²/s |
| `comparison/other_codes.zip` | Static and kinematic COMCOT and adaptive GeoClaw series, time in s and height in m |
| `comparison/compare_features.py`, `comparison/reduce.py` | Process individual runs and reduce the full archive to the plotted and tabulated waveforms |
| `comparison/features_*.csv`, `results/features_*.csv` | Recorded station, feature, filter duration in min, height in m and time in min |
| `comparison/whole_record.py`, `comparison/noaa_method_check.py` | Signed time offsets, first-cycle windows and comparison of two NOAA filter choices |
| `comparison/original_signals_lag_only.csv` | Reference time shifts in min, sample counts and dimensionless correlations |
| `comparison/six_scores.py` | Nonlinear predictions in the fitting windows, with the source held fixed |
| `comparison/compare_codes.py`, `comparison/usgs_v2_codes_features.csv` | Cross-code comparison and recorded heights in m, times in min and correlations |
| `results/lag_comparison.csv`, `results/leading_cycles.csv`, `results/dart_filters.csv` | Lag and packet diagnostics in min and m, correlations and DART filter residuals in cm |
| `results/sixgrid_scores.csv`, `results/sixgrid_sites.csv`, `results/sixgrid_troughs.csv` | Station and pooled errors in mm, dimensionless ratios and gains, Talengen troughs in m and times in min |
| `results/usgs_v2_codes_features.csv`, `results/static_kinematic.csv` | Code comparison and changes in COMCOT extrema in per cent, onset changes in min and correlations |

The raw coastal files count from 23:37:41 UTC. The feature comparison converts to the origin one second later. The whole UTC minute marks are then 0.3, 1.3, 2.3 min and so on. The radar channels are TBSSI rad at Talengen, davo ra2 at Davao and bitu ras at Bitung. The tidal fit uses six harmonics and a normalized Gaussian with a 37 min standard deviation for the slow remainder. Isolated spikes are excluded. Interpolation across short gaps supports filtering, while only measured samples enter the comparison. The model passes through the matching filter after subtracting vertical motion of the instrument.

The pressure record uses a four-day background with a 140 min low-pass filter. The seismic intervals at 0–45 and 81–86 min are bridged for the 6 min low-pass filter and excluded from scoring. The DART prediction is delayed by 0.94692 min. Filters extend to 180 min except for the late Davao extremum and the sample at 187.3 min, which use 240 min. The first signed lobe starts when two consecutive samples of the same sign exceed the station threshold. The earlier table uses that lobe at Davao, while the final table takes the minimum from 23 to 43 min. The earlier table follows the KK all-data trough at Bitung to 116.3 min, beyond the standard 80–115 min search interval.

The lag search tests every integer shift from −15 through +15 min. A positive shift delays the calculation. The search uses the same observed minute marks for every candidate shift. The unshifted coefficient uses all available pairs at zero shift. The windows for this comparison are 85–110 min at DART, 21–110 at Talengen, 23–80 at Davao and 47–110 at Bitung. The test in `whole_record.py` preserves the earlier record choices, including davo ras and mala rad, to isolate the effect of changing the lag search. Missing values at the end of the prediction ruled out all advances in 15 of 18 comparisons. Using a common mask changes 12 offsets. The separate leading-cycle test fits a sinusoid with a linear trend over 120 min and takes one and a half fitted periods. The best correlations at Bitung for USGS v1 and KK on the USGS plane fall from 0.95 and 0.97 to 0.56 and 0.52 when the full record is used.

To examine a new run in `../model/runs/double`, use the following command. It takes about one second for a six-site extraction. The run must cover the requested features.

```sh
python3 comparison/compare_features.py \
    --run "Two faults" ../model/runs/double DART=5,Talengen=1+101,Davao=2+102,Bitung=3 \
    final/double/vertical/disp.multrupt --csv results/double_features.csv
```

The four arguments after `--run` give the label, directory of gauge files, gauge selection and vertical benchmark field. Repeat the option for each source. To read recordings inside `comparison/jagurs.zip`, add `--archive` and replace the directory with the case name, for example `double`. The site selections `original`, `corrected` and `both` correspond to the three main [gauge files](../model/gauges/). The last argument can also name `USGS_v1`, `KK_USGSGRID`, `KK_BEST` or `joint_two_faults` in the uplift table. For KK all data and USGS v2 use the respective `early` displacement directory. The full archive contains the five early and USGS cases, the two-grid control, the earlier joint calculation and the final `double`, `long` and `long_north` runs. The bent model has no recorded nonlinear gauge run. The reducers `reduce.py`, `compare_codes.py` and `six_scores.py` accept `--runs ../model/runs` to use new case directories named as in the archive.

## What the scores and curves measure

The six-grid scores use a 150 min filter horizon, native 0.4 s output, Davao restricted to 23–50 min, Kema at 47–110 min and Malakal at 95–150 min. The other fitting windows coincide with the lag windows. A nonnegative least-squares gain multiplies only the dynamic wave at Talengen. The gain is fitted separately at each extraction depth. A station's ratio is the sum of squared prediction errors divided by the sum of squared observations, both weighted by the inverse of the working variance. The mean ratio gives equal weight to each station. The pooled root-mean-square error uses the unweighted residuals in physical units. The four-site comparison uses Talengen, Bitung, Kema and DART. The five-site score adds Davao and the six-site score also adds Malakal. At the original Talengen point the five-site scores are 0.42 and 120 mm for USGS v2, and 0.84 and 125 mm for the joint two faults. These scores describe the fitting intervals and include the fitted gain.

The three-code comparison uses JAGURS, [COMCOT](https://shop.gns.cri.nz/sr_2011-043-pdf/) and [GeoClaw](https://doi.org/10.1016/j.advwatres.2011.02.016). Each JAGURS series uses the offset at 0.8 s. Both COMCOT series subtract the static run's initial value. The GeoClaw comparison uses the first wet sample. The code table gives model times before the DART delay and uses thresholds of 1 mm at DART and 2 cm elsewhere. The curves in `fig_S1_codes.pdf` include the 0.947 min DART delay and show the independently detided reference series. The correlations use one-minute samples over 180 min. The four-hour crest changes from static to kinematic forcing at Maasim and Glan are −4.08 and −4.77 per cent. At the same two sites the largest absolute excursions change by −1.22 and −2.21 per cent. Subtracting the final static motion before the finite rupture is complete can itself trigger the onset threshold near the fault.

| Curve file in `results/` | Arrays, with indices starting at zero in time |
| --- | --- |
| `early_curves.npz` | The 20 arrays `MODEL_STATION` in m, at minute i + 0.3. The model names are `observed`, `USGS_v1`, `KK_USGSGRID`, `KK_BEST` and `KK_S4`. The station names are `DART`, `Talengen`, `Davao` and `Bitung`. Davao has 240 samples and the other sites 180. |
| `matched.npz` | The 104 arrays `MODEL_STATION_H` in m on the same minute marks, with H equal to 180 or 240. Additional models are `USGS_v2`, `double`, `long` and `long_north`. Additional locations `Harbour` and `Proxy` select Talengen 101 and Davao 102 for all models except `observed`, `USGS_v1` and `KK_USGSGRID`. The eight `MODEL_STATION_plot` arrays hold the four-hour traces of `double` and `long` at the four main stations. |
| `codes_jagurs.npz` | The array `time_s` in s, and the arrays `six_i_m` and `two_i_m` in m, for COMCOT station indices i = 1, 2, 3, 4, 5, 8, 10 and 11. |
| `codes_external.npz` | The arrays `time_s` and `static_i_m` give COMCOT time in s and elevation in m. The arrays `geo_i_s` and `geo_i_m` give GeoClaw time and elevation at the same indices except 1, where the instrument is on dry land in this calculation. The arrays `obs_i_min` and `obs_i_m` give observed time in min and height in m for indices 1 through 5. |

The panel indices 1, 2, 3, 4, 5, 8, 10 and 11 denote Talengen, Davao, Bitung, Kema, DART 52405, Kalamansig, Zamboanga and Mati. Missing observed samples are stored as NaN. The older curves use the longer coastal record for the filter mask. The four-hour traces in `fig_final.pdf` retain the combined forcing field used for the plotted station correction. The feature and score calculations use vertical displacement alone. At the same four-hour horizon the largest difference due to this choice is 0.61 mm at Davao. The blank KK entry at the Talengen harbour point reflects the absence of that gauge in the archived run.
