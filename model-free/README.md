<!-- Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE. -->

# Model-free constraints from the sea-level records

Where could a wave have started, given the arrival times at the gauges? Which periods do the open ocean and the coastal basins have in common? The backward travel times and spectral ratios answer these questions before any particular rupture is selected. The separate forward calculations test the consequences for the four earlier fault models and the possible contribution of three large aftershocks.

Run `make figures` in this folder to redraw `../figures/fig_traveltime.pdf` and `../figures/fig_spectra.pdf` in about four seconds. Run `make tables` for the numerical summaries in `results/table_constraints.txt` in about 0.2 s. Both commands use only the light files. The figures require NumPy, pandas, Matplotlib, Latin Modern, the style from `../style` and Poppler’s `pdftocairo` for the spectra.

## From a gauge to a region of possible origins

The first-arrival field T solves the spherical eikonal equation |∇T| = 1/√(gh) in water of depth h. The fast marching scheme freezes the smallest trial value and updates adjacent wet cells with the upwind quadratic. The surface gravity is 9.81 m/s² and the sphere has radius 6371 km. Each gauge starts the march on the nearest connected ocean cell, with depth restricted to 5–15 m at Davao. Land blocks propagation. The land barrier and constant-depth sphere in `scripts/travel_times.py` check the barrier and the travel time against great-circle distance divided by speed. The 95th percentile of absolute error falls from 20.15 through 12.00 to 7.00 s on meshes of 60″, 30″ and 15″.

The twelve timing readings are explicit in `scripts/locate.py`. The six Philippine agency arrivals and six waveform timings are interpreted as alternative constraints on a point excited at 23:37:42 UTC on 7 June 2026. At each cell the score averages max(0, |T − t| − 2 min) over the chosen stations. The star marks the minimum and the contour encloses scores within one minute of it. This region measures sensitivity to the timings. It has no assigned probability. Including all twelve stations gives 5.394° N, 125.031° E and a mean excess of 5.62 min. Omitting the three Indonesian stations gives 5.577° N, 125.110° E and 2.24 min. The Philippine agency timings alone give 5.619° N.

The early Talengen and Kema excursions have no common point of origin at the earthquake time with a deadline earlier than 28.65 min. Adding Bitung raises the earliest common deadline to 30.0 min. The alternative time constraints use the comparison records, whose original clock begins one second earlier. The first resolved Talengen drawdown and its uncertain physical leading sign are separate entries in `first_motion.csv`. The three Davao radars indicate withdrawal. Bitung, Malakal and DART 52405 indicate a rise. The field reports from the Moro Gulf are in `../observations/data/field`.

The forward test launches waves from every connected wet cell in the source region whose interpolated uplift reaches 10, 50 or 90 per cent of its maximum. The four earliest times to Talengen for the 10 per cent threshold range from 33.03 to 34.40 min. The point-source comparison of opposite propagation directions gives a median absolute difference of 0.55 min over 324 pairs and a maximum of 1.867 min. Comparing the 27 station fields directly gives a maximum of 107 s across 351 distinct station pairs and 103 s across the 66 pairs of the twelve timing stations. The discrete scheme uses the depth at the cell being updated, so the two directions can differ at finite resolution. The SD02 sensitivity study embeds that bathymetry in GEBCO, moves each receiver to a wet cell again and marches backwards. For a comparison at fixed direction use the two rows of `point_times_bathymetry.csv` for the same source and station.

## The spectral and deep-ocean tests

The ratio of tsunami to quiet-sea spectral density suppresses the local transfer function to the extent that both records sample the same linear harbour response. The coastal spectra use half-overlapping Hann windows, accepting windows with at least 75 per cent coverage and normalising by the squared taper on the available samples. The event interval is the first 12 h and the quiet interval extends up to six days back. Frequencies at or above the native Nyquist frequency are excluded. The median ratio at periods from 12 to 16 min for a 240 min window is 924 at Talengen, 183 at Bitung, 109 at Davao and 0.17 at Peleliu. Stronger peaks can occur outside this shared band. The quiet high-rate DART segment supports only one 90 min periodogram per interval, so long periods there have little resolution.

The complex Morlet transform uses a Gaussian width of six radians and periods between 5 and 80 min. A local weight below 0.78 leaves the amplitude undefined. The largest root mean square amplitude between 8 and 45 min gives the dominant period of each packet. Over 20–55, 55–85, 80–115 and 120–205 min the Talengen period decreases from 14.14 to 12.97, 12.42 and 11.39 min. At Davao the period stays near 28 min while the amplitude grows. The eigenmodes and ridge propagation underlying this distinction are calculated in `../basins`.

For the nominal 1137 km path to DART 52405 the programme solves ω² = gk tanh(kh) with g = 9.822 m/s². It adds the estimated phase-speed contributions of elastic loading, gravitational potential, compression and stratification. The inputs for the first three corrections are approximate readings of the 4 km curves in Watada and colleagues, Figure 5b. The stratification fraction is 0.0015. The additional phase time is 0.94692 min at a period of 14 min and depth of 4 km. The group delay from dispersion is tabulated separately. This is a uniform-depth estimate.

For each early aftershock the calculation treats the USGS body-wave magnitude as a moment magnitude for the stress test. The rectangular thrust has a 4 to 3 aspect ratio, length 16 km at magnitude 6.5 and dimensions proportional to the cube root of moment. The half-space calculation varies the plane, rigidity and patch size. At fixed geometry a magnitude increase of 0.3 scales moment and displacement by 10 raised to the power 0.45, about 2.82. Only the nominal west-dipping scenarios propagate for two hours. The linear leapfrog scheme uses harmonic face depths, a reflecting shoreline and an exterior damping layer. These experiments test direct generation by the assumed dislocations. They do not give a universal bound on generation by other mechanisms.

## Files and conventions

| File | Contents and units |
| --- | --- |
| `data/jagurs_stations.csv`, `data/aftershocks.json` | Gauge identifiers, requested and model coordinates in degrees, offset in km and depth in m, and the USGS GeoJSON event query with the original URL. |
| `results/stations_regional.csv`, `source_definitions.csv` | Snapped positions and depth in m, arrival times in min, source seed counts and displacement thresholds in m. |
| `results/march_constant_depth.csv`, `forward_minutes.csv`, `all_source_station_times.csv`, `station_reciprocity.csv` | Analytic checks in s, forward and backward source times in min and station-pair differences in s. |
| `results/onset_reach.csv`, `point_fit.csv`, `best_residuals.csv` | Isochron limits in degrees and km, six fits, areas in km² and timing residuals in min. |
| `results/timing.npz` | The 528 by 600 figure crop contains `lon`, `lat` in degrees, `depth_m` and the score fields `all`, `no_indonesia`, `no_kiamba` and `neither` in min. The contour uses the same single precision as the fields. |
| `results/talengen.npz` | The port approach for the ridge calculation, with `lon`, `lat` and `seconds`. The unsigned integer 65535 denotes dry or unreachable cells. |
| `results/*bathymetry*.csv` | Depth differences over jointly wet cells in m, gauge offsets in km, reverse times and point fits in min. |
| `results/early_pulse_*.csv`, `talengen_pick_*.csv` | Quadratic-tide residuals in cm, correlations of increments, onset alternatives and joint deadlines in min. |
| `results/first_motion.csv`, `enrichment.csv`, `periods.csv`, `packets.csv` | Lobe times and periods in min, amplitudes in m, dimensionless spectral ratios, widths in cycles per min. |
| `results/TBSSI_rad.csv`, `bitu_ras.csv`, `davo_ra2.csv`, `dart_*_spectrum.csv` | Spectra in m² min against period in min. The coastal column suffixes give the Hann window in min. |
| `results/dart_delay.csv` | Long-wave, phase and group times in min. |
| `results/aftershock_displacements.csv`, `aftershock_uplift_m.npz` | Moment in N m, source depths and dimensions in km, displacement extremes in mm. The array contains `lon`, `lat` and vertical displacements in m under keys `us7000srbe`, `us7000src3`, `us7000srcg`. |
| `results/aftershock_us*.csv`, `aftershock_gauges.csv` | Time in min since each aftershock and sea level in m at each named gauge, then absolute peaks in mm and their times. The filename suffix indicates mesh spacing in arcseconds. |

Two-dimensional fields have latitude along rows and longitude along columns. Intermediate `work/station_seconds/` and `work/source_seconds/` files are 4320 by 4320 unsigned arrays of seconds on the GEBCO grid with the same missing-value code as `talengen.npz`. The file `work/uplift.npz` contains `lon`, `lat` and vertical displacement in m for `USGS_v1`, `KK_USGSGRID`, `KK_BEST` and `KK_S4`. The last of these is the KK all-data solution.

## Repeating the calculations

The full run needs SciPy, Pyrocko and a C++17 compiler called `g++`, in addition to the figure packages. Use the complete archive for `../basins/data/gebco_15s.npy`, the SD01 and SD02 grids in `../model/grids` and the four SD02 displacement grids in `../sources/early`. The waveforms and catalogue inputs are in `../observations`. Run `make reproduce` for all 39 recorded CSV and NPZ results in about four minutes on one thread. Allow about 2 GB of temporary storage. The results go to `work/` and the gauge processing to `../observations/work/`. The environment variables `TRAVEL_WORK` and `OBS_WORK` accept alternative absolute paths. The make variable `PYTHON` selects the interpreter. The timings below exclude prerequisites.

| Command | Computation and approximate wall time |
| --- | --- |
| `make regional` | Compile `march.cpp`, run the sphere and barrier tests, march from 27 stations and write the port crop, 81 s. |
| `make forward` | Crop four uplift grids, march from 12 point sources and 12 uplift sets, then compare directions, 78 s. |
| `make locate` | Fit the six station selections and test the early pulses and onset alternatives, 9 s. |
| `make bathymetry` | Repeat with SD02 and compare depth grids, 36 s. |
| `make spectra` | Recompute the gauge series, picks, spectral estimates and first motions, about 18 s. |
| `make delay` | Evaluate the deep-ocean phase and group corrections, 0.3 s. |
| `make aftershocks` | Solve the 15 dislocation scenarios and propagate six nominal cases at 45″ and 90″ with `aftershock_waves.cpp`, about 15 s. |
| `make check` | Compare the working CSV and NPZ results with the recorded files, under 1 s. |

The sources are [GEBCO 2025](https://doi.org/10.5285/37c52e96-24ea-67ce-e063-7086abc05f29), the BATNAS and GEBCO grids described in `../model`, [NCEI event 6173](https://www.ngdc.noaa.gov/hazel/hazard-service/api/v1/tsunamis/runups?tsunamiEventId=6173), [USGS ComCat](https://earthquake.usgs.gov/earthquakes/eventpage/us7000srb1), the [IOC and VLIZ monitoring facility](https://doi.org/10.14284/482) and [NOAA NDBC](https://www.ndbc.noaa.gov/station_page.php?station=52405). Method references are [Sethian, equation 14](https://doi.org/10.1137/S0036144598347059), [Rabinovich, equations 9.24–9.26](https://doi.org/10.1142/9789812819307_0009), [Watada and colleagues, Figure 5](https://doi.org/10.1002/2013JB010841), [Hanks and Kanamori, equation 4](https://doi.org/10.1029/JB084iB05p02348) and [Okada’s elastic half-space solution](https://doi.org/10.1785/BSSA0820021018).
