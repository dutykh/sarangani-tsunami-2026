<!--
Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
-->
# How far south did the Sarangani rupture extend?

The radar measures more than a metre of motion towards the satellite at the tip of the peninsula. Its unwrapped footprint ends near 5.56° N. The question is whether the sea-level records require fault slip farther south, beneath the Sangihe ridge.

The distinction between slip and water displacement is important here. On the preferred pair of faults, slip confined north of 5° N still raises 0.92 km³ of water south of that parallel through elastic deformation. The six tsunami records alone give 0.49 km³ of positive displacement there, of which only 0.02 km³ lies in the ridge corridor. All three fault geometries predict the withheld wave segments slightly better when slip is confined to the north.

This folder covers **Constraints from InSAR and GNSS** and the subsections **Tsunami-only initial sea surface** and **Joint land-and-sea inversions** of **Testing southern rupture beneath the Sangihe ridge**.

## Reading the figures and tables

Run `make figures tables` in this directory. The four PDFs go to [figures](../figures/) and the three tables appear on screen and in [results](results/). The files distributed on GitHub suffice. Each script also runs directly, with no arguments, from any working directory.

| Script | Output | What to compare |
| --- | --- | --- |
| `fig_radar.py` | [fig_radar.pdf](../figures/fig_radar.pdf) | Observed line-of-sight motion, prediction including the scene plane and residual, in m |
| `fig_landslip.py` | [fig_landslip.pdf](../figures/fig_landslip.pdf) | Slip in m in two elastic structures and the radar response in noise units per metre of slip |
| `fig_surface.py` | [fig_surface.pdf](../figures/fig_surface.pdf) | Initial water elevation in m with two restrictions on uplift, and recovery of synthetic checkerboards |
| `fig_joint.py` | [fig_joint.pdf](../figures/fig_joint.pdf) | Slip in m and the percentage of moment recovered south of 5° N from northern sources |
| `table_landmisfit.py` | [tab:landmisfit](results/table_landmisfit.txt) | Five fixed earlier sources with the two radar planes refitted |
| `table_landgeometry.py` | [tab:landgeometry](results/table_landgeometry.txt) | Best prediction score in each family of faults, misfits and peak slip |
| `table_jointfinal.py` | [tab:jointfinal](results/table_jointfinal.txt) | Moment, null counts, misfits, Talengen gain and withheld-wave score |

## Repeating the calculations

The full calculations use the Zenodo distribution, with the same directory tree as the repository. Keep the sibling directories `observations`, `seismic`, `unit-sources` and `style` beside this one. The tested interpreter was Python 3.14.4. The [requirements](requirements.txt) give package versions. The figures need only NumPy, pandas, Matplotlib and the shared style. The published lettering uses LaTeX and Latin Modern. Setting `FIGURE_USETEX=0` allows Matplotlib to typeset the labels without LaTeX.

Run `make check` for a short calculation that solves the five fault models, applies the northern restriction, tests the moment ceiling and refits all 186 sea-surface coefficients. Run `make reproduce` to carry out the full sequence below in about 20 minutes on one CPU core. The timings are approximate wall times. The option `PYTHON=python3.14` selects an interpreter for any make target. Calculations write to `results/` and compare with the fixed observations and fits in `data/` and `models/`. The figure and table scripts always read the recorded values.

| Command | Time | Calculation and expected result |
| --- | ---: | --- |
| `make figures` | 7 s | Four PDFs |
| `make tables` | 1 s | Three tab-separated tables |
| `make check` | 8 s | Maximum slip differences and the maximum Gaussian amplitude difference in m |
| `make land` | 1.3 s | Rebuild the GNSS rows from the station table and refit six radar coefficients for each earlier source in `fixed.csv` |
| `make search` | 2 min 48 s | Score 457 geometries at six smoothing weights in `search.csv`. The leading four scores in `geometry.csv` are 3125, 3180, 3204 and 3747 |
| `make bounds` | 9 s | Compute moment and uplift ranges, including slip distributions in `southern_witnesses.csv` |
| `make coast` | 47 s | Check site medians, concurrent height constraints and the western coast. The inferred vertical motions at Pangyan and Balangonan are 1.07 and 1.28 m |
| `make resolution` | 20 s | Repeat the land residual simulations, checkerboards and sensitivity calculation, including `resolution.csv` |
| `make responses` | 1.3 s | Rebuild the wet mask, observation clock and fitting windows. Compare reciprocal and directly propagated unit responses in `direct_comparison.csv` |
| `make regional` | 1.6 s | Reconstruct the regional quadratic form from 6777 samples at 2.5 km/s |
| `make seabed` | 1 min 35 s | Rebuild three meshes, static displacements and 966 unit-slip fields. Compare Gaussian projections and integrate water volumes in `*_water.csv` |
| `make validation` | 1 min 6 s | Recompute the 24, 24 and 480 sets of joint prediction scores in `*_cv.csv` |
| `make fits` | 5 s | Write slip and predictions for the five models and three northern variants, plus the Gaussian sea surface, in separate directories |
| `make surface` | 2 min 10 s | Repeat 1176 weight choices, constrained and free fits, recovery and null experiments. The withheld scores in `surface_held.csv` are 0.876, 0.861 and 0.890 |
| `make joint` | 8 min 29 s | Repeat the joint fits, controls, withheld predictions and residual simulations. The northern null counts are 78, 66 and 0 out of 100 |
| `make capped` | 4 min 4 s | Refit the gain in each moment-constrained null trial. The corresponding counts are 81, 84 and 0 |
| `make sentinel1-water` | 0.3 s | Recompute the share of each Sentinel-1D block below sea level in the depth grids of the model. 72 blocks lie at least a quarter below sea level, 42 at least half and 4 entirely |
| `make sentinel1` | 1 s | Summarise the 2113 block medians of the ascending Sentinel-1D interferogram, the 2041 land blocks apart. Within 20 km of Glan the land blocks show 2.7 to 12.6 cm of motion towards the satellite, and the two land blocks south of 5.6° N give 2.2 and 4.9 cm |

To vary one assumption, run `python3 invert.py long --north` (about 1 s) or `python3 fit_surface.py` (about 0.3 s). The first command gives 5.43 × 10²⁰ N m and zero southern moment. The second uses the recorded gain and weights. The model names for `invert.py` are `pair`, `layered`, `double`, `bend` and `long`. Options include `--cap 6.12` for the moment ceiling, `--gain 1` for unit dynamic gain, `--dart 1` for equal gauge weights after scaling, and `--omit Talengen` to omit that station. Use `--output results/trial` to keep a new slip solution separate.

## From measurements to slip

The two descending radar scenes have separate offsets and linear trends in longitude and latitude. The inversion estimates these six coefficients jointly with slip. For distance d within a scene, covariance is σ² exp(−d/ℓ), with an additional variance τ² on the diagonal. The far-field variograms use detrended observations north of 6.6° N. The GNSS scales in `gnss.csv` are the standard deviations used for weighting. At PGEN, lower limits of 8 mm horizontally and 12 mm vertically give scales of 8, 19 and 12 mm in east, north and up. At the other stations the scales are 15 mm horizontally and 25 mm vertically.

The five earlier slip distributions remain fixed in the first comparison. The geometry search then fits the two nonnegative slip components at rakes 30° either side of the central rake. For components a and b the slip magnitude is √(a² + ab + b²). A graph Laplacian penalises changes in the slip vector between adjacent patches on the same sheet. Four spatial folds use 18 km blocks. A second partition uses 27 km blocks shifted by 9 km. The land inversions exclude coastal heights. The joint inversions give the five locality reports a scale of 1.2 m and their group a weight of 0.20.

The land fits use a ceiling of 6.12 × 10²⁰ N m. The joint fits leave moment free unless the ceiling is specified. Rigidity is integrated over the area of each patch in each depth layer. The suffixes `500` and `556` identify portions south of 5° N and 5.56° N. The northern restriction removes even a patch crossing 5° N. It leaves 42 patches on either extended pair and 240 on the continued plane.

The moment ranges are sensitivity calculations at a prescribed increase in the penalised objective. For an increase of 13, the two-fault land model admits southern moments from effectively zero through 3.245 × 10²⁰ N m. The column `feasible_max_1e20_Nm` gives a value attained by a slip distribution. The separate `outer_max_1e20_Nm` uses a linear bound on each slip magnitude and gives 3.688 × 10²⁰ N m in this case.

## From the seabed to the gauges

The tsunami-only calculation fits signed amplitudes of 186 Gaussian elevations with a 12 km radius at 1/e of the peak. It penalises the discrete Laplacian and distance from the epicentre. Positive volume integrates only positive elevation. Net volume includes subsidence. The ridge strip extends 15 km either side of the crest in the east-west direction from 4.4° N to 5° N. Boundary rows have half weight. The restricted fits impose an upper elevation of 0.1 mm on wet nodes with a 0.01 mm numerical tolerance. Small positive integrals can therefore remain.

The fault calculation adds vertical displacement to the scalar product of horizontal displacement with the gradient of positive water depth. It integrates this field directly against the reciprocal waves over 124.3° to 126° E and 4.2° to 6.5° N. The Gaussian projection is a separate approximation. The fitting windows use the reciprocal responses at 30 s intervals. The code also reads the independent 5 s direct responses from [unit-sources](../unit-sources/) and repeats the surface fit at the same weights and gain. The largest coefficient change is about 5.6 mm.

The gauge order is Talengen, Davao, Bitung, Kema, DART 52405 and Malakal. Their windows in minutes from 23:37:42 UTC on 7 June 2026 are 21 to 110, 23 to 50, 47 to 110, 47 to 110, 85 to 110 and 95 to 150. The DART prediction includes a delay of 0.94692 min. The Talengen gain multiplies the dynamic wave at the 28 m recorder. The static vertical displacement of the gauge enters separately. A zero gain suppresses that station's dynamic wave only.

The continued plane also uses regional displacements. The calculation in `regional.py` combines two rake components per patch, an 8 s triangular source pulse and a delay of 1 s plus hypocentral distance divided by rupture speed. The velocity search spans 2 to 3.5 km/s. The [seismic calculations](../seismic/) examine rupture with multiple time windows separately.

The surface weight search averages time-block and whole-gauge prediction errors. For the final scores, each of four folds withholds eight-minute segments and excludes a three-minute margin from training. The gain is refitted on the training data. At each station the sum of the fold mean squared errors is divided by the corresponding sum for a zero wave. The reported score averages these six ratios equally. The pooled misfit in mm weights every sample equally before taking the square root.

The null tests add resampled residuals to predictions from a restricted source and solve the unrestricted problem. The code changes residual signs by radar block, GNSS station, coastal site and wave segment. For regional records it randomises Fourier phases jointly across the three components at each station. Null counts measure how often an inversion recovers at least the observed southern share. The recovery quantiles describe simulations at fixed geometry and weights.

## Files and units

Longitudes and latitudes are in degrees east and north. Depths of faults are positive downwards from sea level. The moment unit in columns ending in `1e20_Nm` is 10²⁰ N m. Fractions are dimensionless unless marked as percentages. The two scene codes are `sb6` and `sb7`.

| Path | Contents and units |
| --- | --- |
| `data/radar.csv`, `covariance.csv`, `gnss.csv` | Adaptive cell medians towards the satellite in m, unit look vectors in east, north and up, pixel counts, covariance amplitudes in mm and lengths in km, 14 GNSS offsets in m |
| `data/insar_ds.csv`, `insar_ds_noramp.csv` | Two 591-cell reductions by Amin Rashidi, with a fitted plane or only a reference offset removed, in m. The land fits here use all 920 cells in `radar.csv` |
| `data/sb*_observed.npz`, `sb*_predicted.npz` | Native pixel coordinates `lon`, `lat`, measured `toward_mm` and fitted `predicted_m`. Latitude decreases down each array. Missing pixels are masked with NaN |
| `data/sb*_coast.npz`, `ramp_draws.npz` | Flattened pixel `index`, three-component `look` and `coherence` within 2 km of sites. The six rows of `beta` store intercept in m and two slopes in m per degree for each scene in 250 simulations |
| `data/uplift/*.csv`, `locations.csv`, `coast.csv` | Field reports, digitised map points, comparison sites and five heights used in joint fits, in m. Heights assigned to 17 map points from the nearest named site are proxies |
| `data/geometries.csv`, `slab.csv`, `rigidity.csv` | Geometry arguments in degrees and km, Slab2 node elevations in km, layer depths in km, speeds in km/s, densities in g/cm³ and shear moduli in GPa |
| `data/*_mesh.csv`, `settings.csv` | Patch centres, strike, dip and rake in degrees, dimensions in km, patch area in km², moment per metre of slip, weights and rupture speeds |
| `data/clock.csv`, `waves.csv`, `unit_points.csv` | Validity masks, 293 fitted samples and scales in m, filtered unit step, station indices from zero and recorder locations and depths in m |
| `data/gaussians.csv`, `water_settings.csv`, `regional_samples.csv` | Gaussian centres and radii in km, surface weights and gain, regional times in s and displacements and scales in m |
| `data/ocean.npz`, `coastline.csv`, `ridge.csv` | Unit-source grid vectors `lon`, `lat` and Boolean `wet` mask in increasing latitude, coast segments and ridge axis |
| `data/sentinel1_ascending_T69_blocks.csv`, `sentinel1_hyp3_metadata.txt` | The 2113 block medians of 2 km of the ascending Sentinel-1D interferogram by Amin Rashidi: block centre, displacement towards the satellite in m, unit vector from the ground to the satellite in east, north and up, coherent pixels out of 2500 and median absolute deviation in m; the settings that HyP3 recorded for the product |
| `data/sentinel1_blocks_water.csv` | The share of each of these blocks below sea level in the depth grids of the tsunami model, from 0 to 1, in the order of the table |
| `models/fixed_*.csv`, `fit_*.csv`, `centroids.csv` | Earlier and fitted slip in m, scene planes, misfits, moments and centroids. The layered centroid is labelled `refitted` |
| `models/capped_search.csv`, `selection.csv`, `alternate_cv.csv`, `layered_cv.csv` | Geometry and smoothing scores, selected candidates and alternative spatial partition |
| `models/pair.csv`, `layered.csv`, `resolution.csv`, `bootstrap*.csv`, `checkerboard*.csv` | Land fits on identical faults, response norms after covariance weighting and ramp removal, residual simulations and synthetic recovery. Bootstrap units follow the quantity in each row |
| `models/*bounds.csv`, `site_radar.csv`, `coastal_groups.csv`, `west_anomaly.csv` | Moment and uplift limits, radar comparison, simultaneous height tests and localised vertical motion in m |
| `models/surface*.csv` | Gaussian amplitudes in m, volumes in km³, checkerboard trials and shifts, prediction scores and two sets of null draws |
| `models/double*.csv`, `bend*.csv`, `long*.csv`, `summary.csv` | Extended pair, bent pair and continued plane, northern fits, gains, misfits and residual simulations. The suffix `_ms` denotes a standardised mean square |
| `models/*_folds.csv`, `*_held.csv`, `*_cv.csv` | Errors by fold, prediction ratios by station and weight searches |

The Green functions are in `data/greens/` in the Zenodo archive. For n fault patches the first n columns have the lower rake and the next n have the upper rake. Displacement responses are in m per metre of slip or Gaussian amplitude. The land rows put the radar cells first and GNSS second. The time series follow the row order of `waves.csv` after filtering.

| File | Arrays |
| --- | --- |
| `pair.npz`, `layered.npz` | The matrix `land` has 934 rows and 132 columns |
| `slab_enu.npz`, `layered_enu.npz` | The array `enu` contains east, north and up responses at the 934 land rows followed by the 36 rows of `locations.csv`. The last dimension has 48 or 132 columns |
| `double.npz`, `bend.npz`, `long.npz` | The matrices `land`, `coast`, `site_up`, `direct_wave` and `projection` give static land, coastal and gauge displacements, dynamic waves from the unprojected fields and Gaussian coefficients. The long plane adds `regional`, the 691 by 691 Gram matrix of the scaled design with the observation as the last column |
| `reciprocal.npz` | The arrays `double`, `bend`, `long` contain unfiltered responses at 300 times from 30 to 9000 s, six gauges and 138, 138 or 690 slip components |
| `water.npz` | The matrix `response` has 293 rows and 186 Gaussian columns |

## Rebuilding inputs and changing the mesh

The optional command `make radar GSI=../gsi` takes about 5 s with GDAL's `gdalinfo` and `gdal_translate` and Python's Pillow. Supply the two groups of five GSI GeoTIFFs in that directory with their published names beginning `sb6_220606-260609_` and `sb7_220314-260609_` and ending in `cor`, `int`, `lose`, `losn` or `unw` before the extension. The script reproduces both earlier reductions, the 411 and 509 adaptive cells, the variograms and the radar map arrays in `results/radar/`.

The optional command `make layers FK=st_fk` takes about 5 s with the static FK executable distributed with MudPy 1.5. It rebuilds `layered_enu.npz`. The triangular Slab2 calculation uses the supplied displacement matrix.

The command `python3 seabed.py --runs ../unit-sources/runs` repeats the reciprocal integration when the six receiver simulations are available in separate directories named as in `receivers.csv`. The alternative `--crops` accepts a directory of pre-cut stacks named by receiver label with extension `.npy` and dimensions 300 × 553 × 409, indexed by time, increasing latitude and longitude. This calculation takes about 103 s with pre-cut fields and uses about 630 MB of temporary disk space. The standard reproduction uses the integrated records.

The command `python3 geometry.py pair data/pair_mesh.csv results/new` constructs rectangular dislocation responses and fits a mesh in about 1 s. To examine another geometry, use a separate mesh CSV with unique sheet and patch indices. For `double` or `bend`, add `--bathy ../unit-sources/data/bathy.SD02.grd`. This alternative computes a Gaussian projection of each new patch, about 2.8 s per patch including both rakes. Check the relative errors in `projection.csv` before interpreting the result. The archived joint fits use the unprojected responses.

## The ascending Sentinel-1D interferogram

The descending L-band scenes cannot separate vertical from horizontal motion, so Amin Rashidi computed the ascending C-band interferogram of Sentinel-1D on track 69, from 4 to 16 June 2026, through HyP3, the processing service of the Alaska Satellite Facility, to test whether an ascending orbit could. The interferogram stays coherent on the mainland north of about 5.8° N, where the blocks on land show up to 12.6 cm of motion towards the satellite within 20 km of Glan, but it decorrelates over the steep and vegetated tip of the peninsula: south of 5.6° N only two blocks on land remain, at 2.2 and 4.9 cm, where the L-band scenes measure more than a metre. The article uses the interferogram for this test only, and no inversion uses it.

The table `data/sentinel1_ascending_T69_blocks.csv` holds its block medians. The image of 40 m pixels is cut into blocks of 50 × 50 pixels, and a block is kept when at least 30 per cent of its pixels have a coherence of 0.3 or more. The displacements are positive towards the satellite and relative to the unwrapping reference point of HyP3, at 6.9854° N, 125.2759° E. The unit vector from the ground to the satellite follows from the elevation `θ` of the satellite above the horizontal (`lv_theta`) and the orientation `φ` of its direction, counted counter-clockwise from east (`lv_phi`):

```text
e = cos θ cos φ,     n = cos θ sin φ,     u = sin θ
```

The product was made without the water mask of HyP3, and the product notes of ASF warn that returns over water can then meet the coherence threshold, although they carry no signal, and can disturb the unwrapping nearby. Here 72 blocks lie at least a quarter below sea level in the depth grids of the tsunami model (42 at least half, 4 entirely), and their medians are not motions of the ground. The table `data/sentinel1_blocks_water.csv`, made by `sentinel1_water.py` (`make sentinel1-water`, with the depth grids of the Zenodo archive), gives the share of each block below sea level; the land blocks are those with less than a quarter. The command `make sentinel1` prints the numbers quoted above from the two tables.

The full-resolution product, about 730 MB, is not distributed, since anyone can order it again: the processing is deterministic, and a new order with the same settings gives the same files, except perhaps for the reference point. An order needs a free [NASA Earthdata account](https://urs.earthdata.nasa.gov), costs 15 of the 8000 free monthly HyP3 credits and takes 30 to 60 minutes.

In the browser, sign in to [ASF Vertex](https://search.asf.alaska.edu) and search for the list of the two granules `S1D_IW_SLC__1SDV_20260604T095531_20260604T095601_003085_005566_3755` (reference) and `S1D_IW_SLC__1SDV_20260616T095531_20260616T095602_003260_005B2E_4D19` (secondary). Pair them in the Baseline tool and add the pair to the On Demand queue as InSAR GAMMA with 10 × 2 looks, a phase filter of 0.6, no water mask (the setting of the article; the water mask gives a cleaner product, but a different one), and the look vectors and displacement maps included; download the product once the job has succeeded and unpack it into a directory `DIR`.

With Python, `python3 sentinel1_hyp3.py DIR` submits the same job with the package `hyp3_sdk`, waits for it and unpacks the product into `DIR`.

Then `make sentinel1-blocks S1=DIR` remakes the block medians from the GeoTIFFs `*_los_disp.tif`, `*_corr.tif`, `*_lv_theta.tif` and `*_lv_phi.tif`, with Pillow and NumPy, into `results/sentinel1_ascending_T69_blocks.csv`, and compares them with the recorded table. A different reference point shifts all the blocks by one constant, which the comparison reports before the largest remaining difference. The settings that HyP3 recorded for the product of the article, `S1DD_20260604T095531_20260616T095531_VVP012_INT40_G_ueF_979C` of the job `a0e9be50-2a8a-45b0-813d-76f86cb18ac3`, are in `data/sentinel1_hyp3_metadata.txt`.

## Data and credits

The descending ALOS-2/ALOS-4 interferometric result data were processed by and were provided from the Geospatial Information Authority of Japan [10.57499/RESEARCH_2026_005](https://doi.org/10.57499/RESEARCH_2026_005). The ownership of ALOS-2/PALSAR-2 and ALOS-4/PALSAR-3 data belongs to JAXA.

The ascending Sentinel-1D interferogram contains modified Copernicus Sentinel data 2026, processed by ESA, and was processed by ASF DAAC HyP3 2026 using the hyp3_gamma plugin version 9.1.0 running GAMMA release 20240627 ([HyP3](https://doi.org/10.5281/zenodo.3962581)). Its block medians and the scripts `sentinel1_hyp3.py` and `sentinel1_blocks.py` are by Amin Rashidi.

The GNSS offsets come from NAMRIA PAGeNet and the Nevada Geodetic Laboratory. Coastal reports draw on PHIVOLCS surveys, the University of the Philippines NOAH team and the [GEER reconnaissance report, Figure 4-2](https://doi.org/10.18118/G6NM2F). The sea-level records come from IOC/VLIZ and NOAA NDBC. The [observations](../observations/) directory describes their processing.

The reference sources include the [USGS finite-fault solutions](https://earthquake.usgs.gov/earthquakes/eventpage/us7000srb1/finite-fault), Global CMT and the Kikuchi–Kanamori inversions by Amin Rashidi. The Cotabato geometry comes from [Slab2](https://doi.org/10.1126/science.aat4723). The maps use GSHHG coastlines. The elastic calculations use [rectangular](https://doi.org/10.1785/BSSA0820021018) and [triangular](https://doi.org/10.1093/gji/ggv035) dislocations and the [layered static solution](https://doi.org/10.1046/j.1365-246x.2002.01610.x). The regional profile combines CRUST1.0 and ak135-f. Regional records and Green functions come from EarthScope, GEOFON and [Syngine](https://doi.org/10.1785/0220160210). The wave responses use JAMSTEC's [JAGURS](https://doi.org/10.1007/s00024-015-1049-2), release V0704.
