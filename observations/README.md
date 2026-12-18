<!-- Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE. -->

# Observations and data quality

A rise or fall on a coastal gauge may be the first tsunami wave, a change of tide or a fault in one instrument. The eight coastal records and two bottom pressure records here let the reader follow each measurement from its original clock to the onset interval, first lobe and largest excursion in “Observations and data quality”. The regional map also accompanies “Tectonic setting, earthquake solutions and numerical setup”. The independent timing and noise tests accompany “Clock checks, sensor spikes and early Indonesian disturbance diagnostics” in the Supporting Information.

Run the following commands in this folder. The figures and tables use the light files alone. The shared figure style is in `../style`. The map reads the fault outlines from `../sources/early`. Python needs NumPy, SciPy, pandas and Matplotlib. The figures use Latin Modern and the records figure uses Poppler’s `pdftocairo` to embed the fonts. The times below are approximate wall times on one CPU thread.

```sh
make figures
make tables
make series
```

The first command redraws `../figures/fig_map.pdf` and `../figures/fig_records.pdf` in about four seconds. The second prints the three tables and writes tab-separated copies in `results/` in under a tenth of a second. The third restores the shared `data/sea_level/coastal_gauges.csv` from its compressed copy in about 0.02 s, checking any existing file. The paper’s station names and asterisks are retained. An asterisk means the polarity of the true leading phase remains uncertain.

## Reading the records

The common origin is 7 June 2026 at 23:37:42 UTC. The first whole minute after it is at +0.3 min. Coordinates are in degrees east and north. A blank measurement is unavailable. A time interval is measured from the origin unless the column gives a duration, a period or a clock difference.

| File | Contents and units |
| --- | --- |
| `data/sea_level/coastal_gauges.csv`, `.csv.gz` | The same 80,640 one-minute samples at eight preferred coastal sensors, six days before to one day after the origin. The columns give station, sensor, UTC, minutes, raw level on the sensor datum, fitted tide and residual in m, and status. |
| `data/sea_level/dart_52405.csv` | Water-column height and tide in m, filtered residual in cm, UTC and minutes. The flag identifies seismic intervals bridged before filtering. |
| `data/sea_level/dart_21420.csv` | Water-column height and four band-pass series in m at one-minute spacing. The filter limits in the headings are periods in min. |
| `data/ioc/` | Station metadata and 166 individually compressed JSON responses, with native time, sensor and value. Only water channels have a sea-level interpretation. |
| `data/ndbc/`, `data/dart_path.csv` | NDBC ASCII records of 52405, 21420 and 56003, an optional netCDF comparison at 52405, and the adopted 52405 position and path in km. |
| `data/comparison/` | The independent gauge reduction by Amin Rashidi, including instrument inventory, raw and de-tided pairs in min and m, DART series, and agency reports. Its origin is 23:37:41 UTC. The raw pairs retain fractional minutes and the de-tided pairs use integer minutes. |
| `data/bmkg/`, `data/noaa/`, `data/ncei/` | BMKG and PTWC measurement rows, NOAA CO-OPS Pago Pago minute levels in m and the NCEI event catalogue. |
| `data/usgs/phases.xml`, `data/aftershocks.csv` | USGS seismic phase picks and the 279 events of magnitude at least four used for the map, with UTC, coordinates, depths and location errors in km. |
| `data/field/` | Agency tide-station maxima, survey observations, coastal uplift, digitised GEER sites, the 17 inversion points with uncertainties, GNSS offsets in m and the PGEN daily position series. The field tables distinguish wave height and run-up from horizontal inundation distance, all in m. |
| `data/turning_points.csv` | June tidal extrema, times local to each site, heights in m and datum. |
| `results/stations.csv`, `station_coverage.csv`, `sensor_inventory.csv`, `supplied_comparison.csv`, `regional_screen.csv` | Station positions and distances in km, completeness, cadence in min, noise and matching errors in m, regional signal and noise comparisons. |
| `results/picks.csv`, `observations.csv` | Each of the 241 channel or availability entries and the 280 source-specific observations. Heights are in m and times in UTC or min. Repeated agency reports of one gauge are dependent. |
| `results/clocks.csv`, `bitung_lags.csv`, `predicted_tidal_extrema_clocks.csv`, `seismic_clock_check.csv`, `usgs_picks.csv`, `sensor_glitches.csv` | Lags and phase times in min, correlations, raw and anomalous heights in m. |
| `results/early_*.csv` | Early residuals in cm against a local quadratic tide, pseudo-origin times in min and exceedance counts. |
| `results/dart_*.csv`, `regional_pressure*.csv`, `pressure_overlap.csv` | Filter sensitivity, spectral density in m² min, pressure equivalents in m or cm as labelled, and archive overlap by channel. |
| `results/tide_*.csv`, `pgen_windows.csv`, `pgen_dates.csv` | Survey tide and possible bias in m, daily GNSS fits in m and sensitivity to the endpoint in mm. |
| `results/map_region.npz`, `map_source.npz` | Each contains the cell centres `lon`, `lat` in degrees and `elevation_m`, positive up, indexed by latitude then longitude. The regional image uses four-by-four means and the source image retains the 15″ cells. |
| `results/records.csv` | The plotted coastal interval in min and m. |
| `results/table_observations.txt`, `table_gnss.txt`, `table_surveytide.txt` | The paper’s sea levels in cm, offsets in mm and tidal levels in m. |

The IOC inventory includes 127 stations within 3000 km, with replies containing data at 106. Of these stations, 54 have a channel classified as sea level with median interval one minute and 43 have a radar channel at that cadence. The preferred eight coastal sensors have 80.4 to 96.5 per cent measured coverage in the first twelve hours. The raw and residual series distinguish measured, interpolated, rejected and missing values. Each time tick represents one UTC minute even across gaps. Only measured samples qualify for extrema. The programme subtracts a robust harmonic fit estimated outside the first 24 h and a normalised Gaussian average of the remaining slow component with standard deviation 37 min. The two alternative widths are 25 and 55 min. The scaled median absolute deviation describes the quiet background.

The onset brackets in `scripts/picks.py` are readings of the traces. The code retains the distinction between the sign of a resolved lobe and the physical first motion. Grade B marks a resolved lobe, C a candidate and U an unresolved, auxiliary or unavailable channel. Grade A in the agency compilation identifies a directly reported quantity. The Bitung and Malakal corrections apply to feature times only, advancing `bitu_rad` by 3.1 min and `mala_ra2` by 0.9 min. The preferred traces use `bitu_ras` and `mala_ra3`. The Bitung lags of 3.10 and 3.21 min come from the IOC reduction over 45–230 and 50–105 min. The 3.15 and 3.20 min checks use the comparison reduction over 30–240 and 60–300 min, with a three-second lag increment. The weak early Indonesian excursions are tested against overlapping quiet intervals. Their counts describe the selected windows and do not give independent probabilities.

The one-minute DART bursts contain 360 samples each. At 52405 the 140 min tide filter and 6 min residual filter give the distributed series. The 24 alternatives combine four local baselines, three filter periods and two treatments of seismic shaking. The six harmonic-only cases remain in the file for comparison. At 21420 the table spans the four bands 7–24, 8–28, 10–30 and 6–36 min. The primary IOC event feeds agree exactly with NDBC at all common whole minutes, 266 at 52405 and 254 at 21420. The overlap table separates alternate feeds and slow samples. The 1137 km path to 52405 is the paper’s nominal value used for the delay calculation. The printed NDBC position gives 1137.92 km on a sphere of radius 6371 km.

## Survey and geodetic conventions

The possible error in apparent uplift is the tide at origin minus the tide at the survey visit. The six FES2022 town series use mean sea level and a half cosine between successive predicted turning points, evaluated each minute of 9–19 June in Philippine time. The comparison at Davao uses the separately published station extrema on mean lower low water. Removing the mean datum offset gives 0.02152 m root mean square over 245 common hourly values. This comparison checks the timing and shape of the tide at Davao. It cannot establish the datum at a field site.

The GNSS table reads the three reported estimates at General Santos directly from `gnss_offsets.csv`. Source A is NAMRIA, B the NGL-based estimate and C the earlier KK input. The north component at Davao is unspecified. The trend split matters because the main shock was just before midnight UTC. Fitting the 67 available daily epochs through 7 June and averaging the residuals on 8–10 June gives −31.0, +164.4 and +66.9 mm east, north and up. Including 8 June in the trend and averaging 9–11 June instead gives −29.4, +155.5 and +64.8 mm. The latter reproduces the tabulated offsets and the rounded scatter of the trend residuals, but includes a full post-earthquake day in the fit. Both conventions and their late-time estimates are tabulated in `pgen_dates.csv`.

## Recomputing the measurements

Use `make reproduce` with the recorded inputs and `../basins/data/gebco_15s.npy` from the complete archive. The latter can also be built by `make -C ../basins gebco`. The offline calculation takes about 22 s, writes to `work/` and compares all 33 recorded CSV and NPZ results. The optional NDBC netCDF file is used only for a second comparison. To process the gauges without a depth grid use `make picks survey` followed by `python3 scripts/verify.py`. The figures and table scripts always read the recorded results. Set `PYTHON` on the make command line to select another interpreter. An absolute `OBS_WORK` environment variable selects a new output directory.

| Command | Computation and approximate time excluding prerequisites |
| --- | --- |
| `make inventory`, `make records` | The offline inventory takes 0.05 s. The original channels, one-minute residuals and comparison against 18,884 matching raw samples take 6.4 s. |
| `make clocks`, `make early` | The relative and seismic timing tests and sensor diagnostics take 2 s. The quadratic-tide controls take 0.5 s. |
| `make pressure`, `make spectra` | The pressure filters take 1.5 s. The coastal and DART spectra and Morlet amplitudes take 4.8 s. |
| `make picks`, `make survey` | Screening, picking, compilation and export together take 3.2 s after their prerequisites. The survey and daily GNSS calculations take 1 s. |
| `make map-data`, `make check` | The two depth reductions take 0.5 s. The consistency checks and comparison to the recorded files take about 1 s. |

Intermediate files in `work/native/`, `cleaned/`, `spectra/` and `sea_level/` retain the individual channels and exported series. Each `work/wavelets/*.npz` contains `minute`, `period_min` and `amplitude_m`, with periods along rows and times along columns. The spectral interpretation and its figure are in `../model-free`.

## Data sources and fresh downloads

The [IOC Sea Level Station Monitoring Facility](https://doi.org/10.14284/482) is operated by the Intergovernmental Oceanographic Commission with the Flanders Marine Institute (VLIZ). The deep-ocean gauges belong to the NOAA National Data Buoy Center, including [DART 52405](https://www.ndbc.noaa.gov/station_page.php?station=52405) and [DART 21420](https://www.ndbc.noaa.gov/station_page.php?station=21420). The recorded inputs preserve the measurements used in the paper as the public services may revise their records.

The optional `make test-download` requests one day at Davao, about 2 s for 3,939 observations. A full IOC download uses `python3 scripts/fetch.py`. A station code such as `davo` restricts the request. The command `python3 scripts/sources.py ndbc/june.txt ndbc/21420.txt ndbc/56003.txt` retrieves the NDBC records. Running that script without filenames retrieves the additional sources and extracts the tide and bulletin measurements using lxml. The extraction alone takes about 0.3 s with `python3 scripts/sources.py --reduce work/download`. Network times depend on the services. The default destination is `work/download/`, separate from the fixed input directory.

Positions and reports draw on [USGS event us7000srb1](https://earthquake.usgs.gov/earthquakes/eventpage/us7000srb1), Global CMT, [NCEI event 6173](https://www.ngdc.noaa.gov/hazel/hazard-service/api/v1/tsunamis/runups?tsunamiEventId=6173), BMKG, NOAA CO-OPS, PTWC, [NAMRIA tide stations](https://www.un.org/globalgeospatial/sites/default/files/2026-07/gi-enabler-for-resilience-transformation-sarangani-earthquake2.pdf#page=12) and the [PHIVOLCS Quick Response Team](https://sites.google.com/phivolcs.dost.gov.ph/offshore-sarangani-earthquake/home). Individual links and position qualifications accompany the observations. The field tables include [PhilSA imagery](https://philsa.gov.ph/news/satellite-data-show-earthquake-damaged-areas-coastal-uplift-and-return-of-nighttime-lights/), the [GEER reconnaissance report](https://doi.org/10.18118/G6NM2F), Figure 4-2, and the [UP NOAH survey](https://doi.org/10.5281/zenodo.21988216). OpenStreetMap town and barangay centres can be several kilometres from the measured marks. Digitised coordinates paired with a nearby reported uplift are inversion inputs.

The geodetic series come from [NAMRIA PAGeNet, Table 1](https://pagenet.namria.gov.ph/AGN/Bulletins/Bulletin_PAGeNet-2026_06_08.pdf) and the [Nevada Geodetic Laboratory, PGEN IGS20](https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/IGS20/PGEN.tenv3). TidePlanet supplies the June turning points, including predictions from [FES2022](https://doi.org/10.24400/527896/a01-2024.004). The map uses [GEBCO 2025](https://doi.org/10.5285/37c52e96-24ea-67ce-e063-7086abc05f29).
