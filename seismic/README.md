<!--
Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
-->
# Did the rupture extend south of 5° N?

The stations record late seismic energy. How well do they locate it beneath the Sangihe ridge? A northern rupture alone can produce a sizeable apparent southern moment when its synthetic seismograms are inverted on a longer fault. The tests below compare this leakage with the inferred southern share and ask how much of an imposed 12% southern share the same inversion would recover.

These calculations accompany **Regional seismic waveforms and exact-operator null tests**, **Teleseismic late energy, time windows and moment bounds** and the Supporting Information text **Teleseismic station diagnostics and moment-constraint sweep**. The file [fig_nulltest.pdf](../figures/fig_nulltest.pdf) compares the distributions. The file [fig_S2_late_energy.pdf](../figures/fig_S2_late_energy.pdf) shows the P waveforms, the sensitivity to total moment and the gain in prediction at each omitted station.

## Figures and tables from the recorded data

Run these commands in `seismic/`. The figures and tables need only the small files on GitHub. Each script also runs by itself from any directory. Choose a Python interpreter with `make PYTHON=python3 figures`, for example.

```sh
make figures
make tables
```

| Script | Output | Typical time |
| --- | --- | --- |
| `fig_nulltest.py` | `../figures/fig_nulltest.pdf`, eight distributions with the fitted shares | 1 to 8 s |
| `fig_S2_late_energy.py` | `../figures/fig_S2_late_energy.pdf`, eight waveform comparisons and two diagnostics | 2 to 10 s |
| `table_models.py` | `results/table_models.txt`, moment, magnitude and southern percentage under two rigidity conventions | < 1 s |
| `table_tests.py` | `results/table_tests.txt`, real fits, percentiles, exceedance counts, calibration and prediction | < 1 s |
| `table_si_tele.py` | `results/table_si_tele.txt`, all 22 stations in the order of the Supporting Information table | < 1 s |
| `table_moment.py` | `results/table_moment.txt`, all 11 penalty weights and both variance reductions | < 1 s |

The tables require NumPy. The figures also use Matplotlib and the shared `../style/house_style.py`. LaTeX with Latin Modern, `kpsewhich` and `dvipng` gives the typography of the paper. The inversions use SciPy and the regional records are read with ObsPy. The calculations were tested with Python 3.14.4, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2 and ObsPy 1.5.2.

## Repeating the calculations

Use the complete Zenodo archive for the following commands. It contains the raw regional records and the three sets of Green's functions at the paths given below. No network access is needed. The P-wave calculation starts with the observed samples and the four-window matrix in `data/tele_G_n4t6.npz`. The raw teleseismic records and the construction of that matrix are outside this dataset.

```sh
make reproduce DRAWS=24
make reproduce
```

The first command takes about 7 min with two workers. It computes all the observed-data fits, performs every station omission and includes the noiseless case and the first 24 noisy draws of each test. The second uses all 11,300 noisy draws and 23 noiseless controls. Allow roughly one to two hours for the complete calculation, depending on the processor and memory bandwidth. The two commands are alternatives. Each writes to `work/`, leaving `data/` intact. Set the environment variable `SEISMIC_WORK` to keep different runs in separate directories. Allow about 1.2 GB of disk space for the matrices and several GB of RAM. The default is `WORKERS=2` with one numerical thread per worker. Use `WORKERS=1` for serial execution or on systems without the Unix fork operation.

| Command | Computation and output in `work/` | Time for this step |
| --- | --- | --- |
| `make process` | `process_regional.py` removes the instrument responses, rotates, filters and writes `obs_regional.npz` | 2 to 3 s |
| `make operators` | `operators.py` constructs six regional matrices and writes the component lags | 15 to 17 s |
| `make regional` | `regional.py` solves R1 and R2, writes the slip vectors, posterior estimates, two ABIC curves, fits and late moment | 42 s |
| `make crossval` | `crossval.py` omits each regional station in turn and writes `loso_cv.csv` | 19 s |
| `make joint` | `joint.py` fits P alone, P with land data and all data, writing `seismic_fits.csv` | 24 s |
| `make diagnostics` | `diagnostics.py` writes the 22 P traces and predictions, station diagnostics and both moment tables | 22 to 25 s |
| `make ensembles DRAWS=24` | `null_tests.py` writes all 13 files under `null_tests/`, with 24 noisy draws per test | 269 s |
| `make verify DRAWS=24` | `verify.py` compares the arrays, tables and individual draws, checks spectrum preservation and tests the prescribed southern fractions | < 2 s |

The times exclude prerequisites, which Make runs automatically. The two reproduction commands end with verification. For a complete run use `make verify` without a draw limit. The regional operators use the archived displacements so that instrument processing can be checked independently. To propagate freshly processed displacements instead, run `python3 operators.py --obs work` followed by `python3 regional.py`, `python3 crossval.py`, `python3 joint.py` and `python3 null_tests.py` in the same environment.

The following targets select individual groups of ensembles. The counts are per null and per reverse test, except for calibration, where each percentage defines one test. The times are indicative wall times of the complete ensembles, with up to three workers. A limit such as `DRAWS=24` works with each target. For a single case after `make regional`, use, for example, `python3 null_tests.py --cases teleseismic_8_windows --workers 2 --draws 24`.

| Target | Cases in `data/null_tests/` (CSV stems) | Noisy draws | Approximate full time |
| --- | --- | --- | --- |
| `make regional-tests` | `regional`, `regional_r2truth` | 1000, 500 | 34 and 11 min |
| `make calibration` | `calibration_03`, `calibration_06`, `calibration_09` | 300 each | 9 min together |
| `make tele-tests` | `teleseismic_4_windows`, `teleseismic_8_windows` | 1000, 300 | 10 and 20 min |
| Same target | `teleseismic_4_windows_22`, `teleseismic_4_windows_smooth` | 500, 300 | 5 and 8 min |
| `make joint-tests` | `teleseismic_geodetic_4_windows`, `teleseismic_geodetic_8_windows` | 500, 300 | 3 and 6 min |
| Same target | `all_data_4_windows`, `all_data_8_windows` | 500, 300 | 3 and 7 min |

## How to read the tests

The plane strikes 181°, dips 40° and consists of 8 km squares. The northern plane ends at 5° N and contains 240 subfaults. The extension adds 105. Each slip coefficient is non-negative and belongs to one subfault, one of two orthogonal rakes (45° and 135°) and one time window. Summing over time first gives the two components of slip. Multiplying their Euclidean norm by the subfault area and rigidity gives its scalar moment. The seismic calculations use 40 GPa down to 24 km and 72 GPa below, and count a patch as southern when its centre lies south of 5° N. The second calculation in `table_models.py` integrates the layered rigidity over the patch and clips its area at 5° N.

**Regional motion.** The regional records start at 23:37:41 UTC on 7 June 2026, one second before the origin used for the sea-level series. The band runs from 0.006 to 0.025 Hz. The strong-motion LN channels replace the clipped broadband record at IU.DAV. At each station the three components share one inverse peak weight. The prediction uses a five-sample pulse with weights (1, 2, 3, 2, 1)/9 on the one-second grid. Component lags maximise correlation over shifts of up to 40 s either way. After alignment the fit uses samples at 2 s spacing.

The first window opens at the hypocentral distance divided by 3 km/s, to the nearest second. Successive windows open every 6 s. With four windows the latest openings are 50 s in the north and 64 s in the south. The late-moment diagnostic sums the norms of the slip vectors in windows opening at or after 50 s, before combining the windows. Southern patches supply 94% of that moment in R1 and 93% in R2. With eight windows the northern plane alone reaches variance reduction 0.7135. Extending it raises this to 0.7163. Both eight-window regional fits estimate their own lags. The recorded regional null distribution is for four windows.

**Inversions.** For data d and prediction p the variance reduction is VR = 1 − ‖d − p‖²/‖d‖². The gain is the extended-plane VR minus that for the northern plane. The smoothing operator is the spatial Laplacian applied separately to each rake and window, with a free upper edge and fixed sides and bottom. The R1 fit divides the waveform residual by the data norm and uses smoothing weight 0.03. The R2 fit takes every tenth row of the stacked regional data, evaluates the Gaussian ABIC on 37 logarithmically spaced values of α² and solves non-negative least squares at the minimum. The column prefix `R2_fixed` retains the relative smoothing chosen from the observations for each plane. The R2 gains in the null tests refer to the thinned data. Regional cross-validation omits all three components at once, holds the alignment and station weights fixed and pools the held-out residual and data energies.

**Synthetic earthquakes.** The null uses a northern-only fit on the same operator. The reverse test adds the R1 southern pattern scaled to 12% of the total moment. Extra time windows in that pattern are initially empty. Each station component receives independent random Fourier phases from its northern-fit residual in the null or its extended-fit residual in the reverse test. This preserves the amplitude spectrum, mean and circular autocorrelation of the trace. Static residuals are permuted and given random signs separately within each uncertainty-scaled data block. Draw zero has no added noise. Each positive draw number determines its own random stream.

The reported fraction P counts noisy null draws reaching or exceeding the specified observation. A count of zero has empirical resolution 1 divided by the number of draws. The final histogram bin includes the one P-only eight-window reverse draw above 28%. The percentiles use the unmodified shares. Calibration interpolates the median and the limits of the central 90% interval from 0 to 12%. The table gives both 300 draws per level and the result using all 1000 at the two endpoints.

**Teleseismic motion.** The P-only test uses 25 stations and smoothing 0.03. The two four-window checks either omit NFK, GIRL and FUTU or raise the smoothing to 0.3. The joint tests use the remaining 22 stations, smoothing 0.01 and a moment weight of 0.3. Each block is divided by its own data norm. Uplift has weight 0.3 and each other data block has weight one. The last four P windows are delayed copies of the fourth by 6, 12, 18 and 24 s, with zero padding. The all-data tests estimate regional lags from a preliminary P inversion at each window count.

The matrix experiments use P traces without additional station lags. In the four-window P-plus-land case, 9 of 500 null shares reach the lagged model's 8.12%, while 2 of 500 reach the matrix fit's 9.55%. The first comparison is the one in `fig_nulltest.pdf`. With eight windows the fitted share is 7.30% and the median recovered from a true 12% is only 6.85%. The separate experiment with P station lags is represented by its two baseline slip models and the reported summary values. The individual 200 draws, applied time shifts and station-by-station refits for that experiment are unavailable. Its 12 km correlated radar-noise check is reported separately from the independent draws.

**Moment constraint.** The penalty uses the sum of the non-negative rake coefficients weighted by rigidity and area, divided by 6.310 × 10²⁰ N m (Mw 7.80). Its squared departure from one is multiplied by the square of the penalty weight. The plotted moment uses the length of the resultant slip vector on each patch. The two definitions differ when both rake coefficients are positive. The vertical line at Global CMT Mw 7.79 is a reference. The sweep reports radar VR in physical displacement units, whereas the joint-fit table uses the uncertainty-scaled radar residuals.

## Data and units

Paths in this table start at `data/`. Angles are in degrees, times in seconds, slip in metres and scalar moment in N m unless otherwise specified. Variance reductions, gains and correlations are dimensionless. Empty CSV fields denote inapplicable quantities. Files marked **archive** are in the complete Zenodo deposit.

| Path | Contents and units |
| --- | --- |
| `regional/raw/*.mseed` **archive**, `regional/resp/*.xml` | The 43 regional miniSEED files in instrument counts and 12 StationXML inventories including the separate IU.DAV strong-motion response |
| `regional/obs_regional.npz` | Displacements `d` (11 stations × 3 components Z, N, E × 1500 one-second samples), station codes `stations`, fit limits `win0`, `win1`, distance `dist_km`, azimuth `az` and frequencies `fmin`, `fmax` in Hz |
| `regional/greens_plane_5.0-6.15N_d2.npz` and `regional/greens_plane_4.55-5.0N_d2.npz` **archive** | Displacement `G2` (240 or 105 subfaults × 2 rakes × 11 stations × 3 components × 750 samples), in m for reference moment `M0` = 10¹⁹ N m. The array `t` is the original one-second grid, so use `t[::2]` for `G2`. The other arrays are station codes `stations`, Earth model `model` and plane label `jdir`. |
| `tele_G_n4t6.npz` **archive** | P records `d` (7500 samples) and responses per metre of slip `G` (7500 × 2760) in the same native amplitude scale. The file gives no absolute amplitude unit. The column descriptors `meta` are zero-based subfault index, rake and zero-based window index. The other arrays are `stations` (25 codes), `nt` (300 samples per station), `dt` (0.5 s), `vr` (rupture speed 3 km/s), `tau` (6 s) and `nwin` (4). |
| `models/subfaults_long_plane.csv`, `models/model_*.csv`, `models/abic_R2_long.csv` | Geometry, R1 and the two lagged joint models, and the R2 Gaussian slip estimate, standard deviation and non-negative fit. Length, width and depth are in km. The field `unit_dir` identifies the source element. |
| `land/insar_ds.csv`, `land/coseismic_offsets.csv`, `land/uplift_points_for_inversion.csv` | Radar displacement towards the satellite and scatter in m, look vectors and pixel counts, PGEN east, north and up offsets and scatter in mm, and assigned uplift and uncertainty in m |
| `land/rigidity.csv` | Layer boundaries in km, wave speeds in km/s, density in g/cm³ and shear modulus in GPa |
| `regional_lags.csv`, `regional_slip.npz` | Distance in km, three lags, sample count and peak weight in inverse metres. The vectors `R1_full`, `R1_north`, `R2_full` and `R2_north` contain 2760 or 1920 slip coefficients ordered by patch, rake, then window. |
| `regional_fits.csv`, `late_moment.csv`, `loso_cv.csv`, `seismic_fits.csv` | Observed fits on both planes, last openings and late shares in percent, regional predictions with one station left out, and P and joint model fits |
| `null_tests/*.csv` | One row per synthetic earthquake, giving test, draw, recovered southern percentage, magnitude and variance reductions for the two planes |
| `station_geometry.csv`, `teleseismic_stations.csv` | Azimuth and epicentral distance, fits and gains before and after station omission, and time of peak absolute southern contribution after P onset |
| `p_traces.npz` | Codes `station`, times `time_s` after P onset and 22 × 300 arrays `observed`, `full`, `north` (separately fitted) and `south` (southern part of the full solution). The plot divides all four traces by the observed absolute peak at each station. |
| `moment_constraint.csv`, `moment_constraint_full.csv` | The same 11 fits at tabulated and full precision, with weight, moment in 10²⁰ N m, magnitude, southern percentage, P and radar VR |
| `lagged_null.csv`, `lagged_gains.csv`, `lagged_summary.csv` | Published aggregates for P plus land with P station lags, including the null percentiles, selected gains and two moment constraints |

The generated files `work/regional_{4,8}_{full,north,joint}.npz` contain the weighted prediction matrix `Gr` per metre of slip, weighted observations `dr` and a station index `reg_idx` (station, samples per component and weight). The labels distinguish the extended plane, the shorter plane with its own alignment and the regional block aligned using P waves. The files `work/abic_curve_{240,345}.csv` give α², its relative value, ABIC and the variance reduction of the Gaussian mean. The modules `files.py`, `inversion.py` and `okada85.py` supply paths and table formats, solvers and synthetic sources, and static displacements, respectively.

## Downloading the regional inputs again

The optional network commands below write to `work/download/`. Use `python3 download_regional.py --plan` and `python3 syngine.py --plan` to list or count the requests offline. A full waveform download takes about one minute. The 690 Syngine requests take an estimated half hour at 2.5 s per request, with the actual time set by the service. A small test is `python3 syngine.py --first 1 --last 1`. Subfault numbers run from 1 to 345. Each completed request saves a one-second Z, N, E displacement array under `work/download/syngine/` for reuse. A completed plane is low-pass filtered at 0.1 Hz with a sixth-order Butterworth filter in both directions and sampled every 2 s.

```sh
make downloads
python3 process_regional.py --input work/download
make greens
python3 operators.py --obs work --greens work/download
```

These commands use the archived station order, coordinates and fault geometry. The station and waveform queries cover five minutes before the regional origin to 25 minutes after it.

## Sources and credits

Amin Rashidi provided the regional waveforms and responses, fault geometry, Green's functions, P matrix, baseline models and reduced land inputs. The seismic records come from EarthScope and GFZ GEOFON through FDSN services. The regional networks are [GEOFON](https://doi.org/10.14470/TR560404), the Global Seismograph Network [II](https://doi.org/10.7914/SN/II) and [IU](https://doi.org/10.7914/SN/IU), the Malaysian National Seismic Network (MY) and Pacific21 (PS, ERI/STA). The regional synthetics use [Syngine](https://doi.org/10.1785/0220160210) with the model `ak135f_5s`. The common layered profile uses CRUST1.0 over the ak135-f model distributed with Pyrocko. The reference magnitude is from the Global CMT Project.

The Geospatial Information Authority of Japan processed and supplied the [ALOS-2 and ALOS-4 interferograms](https://doi.org/10.57499/RESEARCH_2026_005). JAXA owns the PALSAR-2 and PALSAR-3 data. These seismic joint tests use 591 block medians after removing a plane fitted north of 6.1° N in each descending scene, PGEN offsets with scatter from the Nevada Geodetic Laboratory daily series, and 17 approximate uplift constraints. The latter assign PHIVOLCS values from nearby named sites to locations digitised from the [GEER reconnaissance map](https://doi.org/10.18118/G6NM2F). The assignments and uncertainties are explicit in the CSV. The separate land inversion in the paper uses its own radar reduction and GNSS set and reserves uplift for comparison.

The static responses follow [Okada](https://doi.org/10.1785/BSSA0750041135). The smoothing criterion follows [Yabuki and Matsu'ura](https://doi.org/10.1111/j.1365-246X.1992.tb00102.x). The phase randomisation follows [Theiler and colleagues, Section 2.4.1](https://doi.org/10.1016/0167-2789%2892%2990102-S).
