<!-- Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE) -->
<!-- Author: Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran) -->

# sarangani-tsunami-2026: the tsunami of the 7 June 2026 Sarangani earthquake

This repository holds the codes and the data of the article:

> **The tsunami of the 7 June 2026 Mw 7.8 Sarangani earthquake: basin modes, ridge-trapped waves and limits on southern rupture**
>
> Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, United Arab Emirates) and Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran; corresponding author)
>
> Submitted for publication in December 2026, under review.

![The three gravest normal modes of Davao Gulf, with periods of 60.7, 43.1 and 28.2 minutes, and the Davao tide gauge as a white dot](docs/davaomode.svg)

The three gravest normal modes of Davao Gulf on the depths of the tsunami model (the figure `fig_davaomode.pdf` of the article), with periods of 60.74, 43.08 and 28.24 minutes; the white dot is the Davao tide gauge. The mode of 28.24 minutes keeps about a third of its largest amplitude in the water next to the gauge, whereas the modes nearest to it in period, of 27.61 and 26.68 minutes, carry less than one per cent there. The large late waves recorded at Davao, one to three hours after the earthquake, are this mode ringing: they need no delayed source.

The repository redraws the 17 figures of the article and of its Supporting Information and prints the numbers of its tables from the recorded results, and it holds the observations in processed form, the source models, the nested tsunami model with its depth grids, the responses of 186 unit sources at the gauges, and the computations behind every result, each of which can be repeated by one documented command.

## The event and what the article finds

The earthquake of moment magnitude 7.8 struck on 7 June 2026 at 23:37:42 UTC off the southern tip of Mindanao. Its tsunami was recorded from Sulawesi to Palau and at the deep-ocean gauge DART 52405, and the largest coastal waves arrived one to three hours after the shock, which no finite-fault source built from seismic and geodetic observations seemed to explain. Analysing all the public coastal and deep-ocean sea-level records, the regional and teleseismic waveforms, the GNSS offsets, the full ALOS-2 and ALOS-4 descending interferograms, an ascending Sentinel-1 interferogram and three tsunami codes, the article shows that the comparison choices, the dynamics of the basins and the local bathymetry account for most of the mismatch. Compared wave by wave, at consistent coordinates, with identical filters and with the elastic delay of the deep ocean, the earlier sources already recover the timing of the principal arrivals. Davao Gulf rings in its 28.2-minute normal mode, and waves trapped along the submarine Sangihe ridge reach Talengen with normal dispersion and strong harbour amplification; the article also corrects a misprint in the frequency equation of the stepped ridge of Buchwald (1969). The radar and GNSS data narrowly prefer a deep west-dipping thrust paired with a steep shallow thrust beneath the tip of the peninsula, bound the mainland uplift near 1.1 to 1.3 m and cannot resolve slip south of 5° N. Null tests with phase-randomised noise, extended time windows and bounds on the moment show that neither the seismic nor the tsunami records require slip beneath the ridge, while a timing shift of 14 minutes at Davao traces back to an error of the GEBCO 2026 grid, which closes the Pakiputan Strait.

## The mathematics

The tsunami model solves the nonlinear long-wave equations with Manning friction,

```text
∂η/∂t + ∇·[(h + η) u] = 0,
∂u/∂t + (u·∇) u + g ∇η = − g n² |u| u / (h + η)^(4/3),
η(x, y, 0) = u_z + ε u_H·∇h,
```

where `η` is the elevation of the sea surface, `h` the depth at rest, `u` the depth-averaged velocity, `g = 9.81 m s⁻²` and `n = 0.025 s m^(−1/3)`. The seabed displacements `(u_z, u_H)` of a fault come from rectangular dislocations in an elastic half-space (Okada, 1985); the earlier sources lift the sea surface by the vertical displacement alone (`ε = 0`), and the joint sources of the article add the horizontal advection of the sloping seabed (`ε = 1`, Tanioka and Satake, 1996).

The late waves are read on the linear, frictionless equation `∂²η/∂t² = g ∇·(h ∇η)`. A normal mode `η = Φ(x, y) e^(−iωt)` of Davao Gulf solves

```text
∇·(h ∇Φ) + (ω²/g) Φ = 0,      h ∂Φ/∂n = 0 on the coast,      Φ = 0 across the open mouth,
```

and a wave `φ(x) e^(i(ky − ωt))` trapped on a ridge running along `y`, with `x` across it, solves the eigenproblem and travels at the group speed

```text
d/dx (h dφ/dx) + (ω²/g − k² h) φ = 0,                 dω     g k   ∫ h φ² dx
                                               c_g  = ──── = ───── ─────────── .
                                                       dk      ω     ∫ φ² dx
```

For the stepped ridge of Buchwald (1969), a crest of half-width `L` and depth `H₂` between flanks of depths `H₁` and `H₃`, the corrected frequency equation of the even and odd trapped modes reads

```text
(s² − μ₁ μ₃ r₁ r₃) tan(2 L s) = (μ₁ r₁ + μ₃ r₃) s,
```

with the product `μ₁ μ₃` where the printed paper has `μ₁ μ₂`, a quantity it never defines (`s`, `r₁`, `r₃`, `μ₁ = H₁/H₂` and `μ₃ = H₃/H₂` as in Buchwald's paper).

The linear equations are self-adjoint, so the record at a gauge `x_r` of any initial sea surface `η₀` is the integral of `η₀` against one Green's function computed backward from that gauge,

```text
η(x_r, t) = ∫ G(x, x_r, t) η₀(x) dA(x),
```

and the 186 Gaussian unit sources, `exp(−|x − x_k|²/R²)` with a peak of 1 m, `R = 12 km` and centres on a 12 km grid, make the tsunami of any sea surface `η₀ ≈ Σ c_k exp(−|x − x_k|²/R²)` the sum `Σ c_k η_k(x_r, t)` of their recorded responses.

## Quick start

From the root of the repository, with Python 3.14:

```sh
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
make figures              # the 17 figures of the article, from the recorded results
make tables               # the numbers of its tables, into the folders results/
python3 fetch_data.py     # the heavy files, from the Zenodo record of the repository
make reproduce            # every computation again
```

`make figures` and `make tables` need only the files of this repository and take about a minute. The heavy files (the depth grids of the tsunami model, the seabed displacements of the sources, the gauge records of the simulations, the responses of the unit sources, the seismograms and the Green's functions, about 1 GB in all) are kept in the Zenodo record of the repository, doi:10.5281/zenodo.25393379, one archive per folder; `fetch_data.py` puts them back at their places and checks each against `heavy-files.sha256`, and `python3 fetch_data.py seismic` fetches the files of one folder only. `make reproduce` then repeats the computations behind the recorded results, folder by folder, and compares what it finds with them. On a desktop computer (Ubuntu 26.04, AMD Ryzen 9 9950X3D, one thread in each process) it takes about an hour and a half, most of it in the 11 300 random draws of the seismic tests, which run in two processes; `make -C seismic reproduce DRAWS=24` repeats those tests with 24 draws each in about seven minutes. Every folder has a README that explains what it computes, lists its files with their units and gives each finer target of its Makefile with its running time. The figures drawn by the scripts are identical, pixel for pixel at 150 dots per inch, to those of the submitted article, and the tables printed by the scripts agree with it number for number. Two figures, `fig_records.pdf` and `fig_spectra.pdf`, have their fonts embedded by Cairo, which writes the time into the file, so git reports them as modified after each drawing although their pages are unchanged.

## Contents

| Folder | What it holds |
| --- | --- |
| `observations/` | The sea-level records of the IOC monitoring facility and of the deep-ocean gauges DART 52405 and 21420, their quality control, clocks, tides and picks, the GNSS offsets, the field surveys and the tide at the survey times, and the map of the event; the one-minute records of the eight coastal gauges and of the two DART gauges, as compared with the models |
| `model-free/` | What the records say before any source model: the backward travel times that locate the source, the first-motion polarity, the spectra and their ratio to the background, the elastic delay of the deep ocean, and the tests that exclude a tsunami from the aftershocks |
| `basins/` | The normal modes of Davao Gulf, the waves trapped on the Sangihe ridge, and the stepped ridge of Buchwald (1969) with its corrected frequency equation |
| `model/` | The nested tsunami model shared by every simulation: the six depth grids, the gauges as supplied and as corrected, the settings of JAGURS and the builders of the cases |
| `sources/` | Every source model of the article, from the USGS and Kikuchi–Kanamori solutions to the final joint sources, with their seabed displacements; the wave-by-wave comparison with the records, and the same source computed by three tsunami codes |
| `geodesy/` | The descending ALOS-2 and ALOS-4 radar data, the ascending Sentinel-1D interferogram and the GNSS offsets in reduced form, the search of the fault geometry, the land inversions and the bounds on coastal uplift, the initial sea surface inverted from the tsunami alone, and the joint land-and-sea inversions |
| `unit-sources/` | The 186 Gaussian unit sources, their responses at the gauges, and the check of these responses against the reciprocal Green's functions |
| `strait/` | The Pakiputan Strait in GEBCO 2025 and GEBCO 2026, the bridge survey of its depths, and the timing of the tsunami at Davao |
| `western/` | The western near field: the tide gauges of Kiamba, Maasim and Kalamansig against the run-ups surveyed along the Moro Gulf |
| `seismic/` | The regional and teleseismic tests of slip south of 5° N: null and reverse experiments with phase-randomised noise, time windows, bounds on the moment and station diagnostics |
| `figures/` | The 17 figures of the article and of its Supporting Information, as vector PDF |
| `style/` | The figure style of the article |
| `fetch_data.py`, `heavy-files.sha256` | The script that fetches the heavy files from Zenodo, and their list with their SHA-256 |
| `requirements.txt` | The Python libraries, with the versions of the recorded results |

## Figures and tables

Each figure is drawn by one script from the recorded results of its folder, and the README of that folder names the computations that wrote them.

| Figure | What it shows | Drawn by |
| --- | --- | --- |
| `fig_map.pdf` | The tectonic setting, the sea-level stations and the source region | `observations/fig_map.py` |
| `fig_records.pdf` | The de-tided sea level over the first four hours at six coastal gauges | `observations/fig_records.py` |
| `fig_traveltime.pdf` | The backward eikonal localisation of a point source | `model-free/fig_traveltime.py` |
| `fig_spectra.pdf` | The spectra of the tsunami and of the background, and their ratio | `model-free/fig_spectra.py` |
| `fig_davaomode.pdf` | The three gravest normal modes of Davao Gulf | `basins/fig_davaomode.py` |
| `fig_ridge.pdf` | The trapped waves along the Sangihe ridge: group speeds and guided arrival times | `basins/fig_ridge.py` |
| `fig_threesources.pdf` | The four earlier sources against the records, wave by wave | `sources/fig_threesources.py` |
| `fig_radar.pdf` | The observed and modelled radar displacement for the two-fault land model | `geodesy/fig_radar.py` |
| `fig_landslip.pdf` | The slip and the resolution of the two-fault land model | `geodesy/fig_landslip.py` |
| `fig_nulltest.pdf` | The moment south of 5° N in the null and reverse experiments | `seismic/fig_nulltest.py` |
| `fig_surface.pdf` | The initial sea surface inverted from the six tsunami records alone | `geodesy/fig_surface.py` |
| `fig_joint.pdf` | The joint land-and-sea slip inversions | `geodesy/fig_joint.py` |
| `fig_final.pdf` | The nonlinear six-grid simulations of the final joint sources | `sources/fig_final.py` |
| `fig_strait.pdf` | The Pakiputan Strait in GEBCO 2025 and GEBCO 2026, with the bridge survey | `strait/fig_strait.py` |
| `fig_S1_codes.pdf` | The USGS v2 source computed with JAGURS, COMCOT and GeoClaw | `sources/fig_S1_codes.py` |
| `fig_S2_late_energy.pdf` | The teleseismic late energy, the moment constraint and the station gains | `seismic/fig_S2_late_energy.py` |
| `fig_S3_nearfield.pdf` | The western gauges against the Moro Gulf run-ups | `western/fig_S3_nearfield.py` |

Each table of the article is printed by one script into the folder `results/` beside it.

| Table of the article | Printed by |
| --- | --- |
| The finite-fault source models | `sources/table_sources.py` |
| The primary sea-level observations | `observations/table_observations.py` |
| The coseismic GNSS displacements | `observations/table_gnss.py` |
| The predicted tide at the field surveys | `observations/table_surveytide.py` |
| The earlier sources against the observed features, and the final joint sources against them | `sources/table_waves.py` |
| The fit of the earlier sources to the radar and GNSS data | `geodesy/table_landmisfit.py` |
| The best geometry of each fault family | `geodesy/table_landgeometry.py` |
| The joint land-and-sea inversions | `geodesy/table_jointfinal.py` |
| The model gauges and their corrections (Supporting Information) | `model/table_si_gauges.py` |
| The teleseismic station diagnostics (Supporting Information) | `seismic/table_si_tele.py` |

The other table scripts print the numbers that the text of the article quotes: the modes and group speeds (`basins/table_modes.py`), the point-source, spectral and aftershock tests (`model-free/table_constraints.py`), the reciprocity and the limits of the unit sources (`unit-sources/table_reciprocity.py`, `unit-sources/table_limits.py`), the strait and the timing at Davao (`strait/table_strait.py`), the western maxima (`western/table_western.py`), and the moments, the null tests and the moment sweep of the seismic tests (`seismic/table_models.py`, `seismic/table_tests.py`, `seismic/table_moment.py`).

## Data and their sources

All the observations are public. The coastal sea-level records come from the Sea Level Station Monitoring Facility of the Intergovernmental Oceanographic Commission, operated with the Flanders Marine Institute (VLIZ and IOC, doi:10.14284/482), and the deep-ocean pressure records from the NOAA National Data Buoy Center. The regional seismograms were obtained through the FDSN web services of the EarthScope Consortium and of the GFZ GEOFON data centre, and their Green's functions from Syngine (Krischer et al., 2017, doi:10.1785/0220160210). The descending ALOS-2 and ALOS-4 interferometric results were processed by and provided from the Geospatial Information Authority of Japan (doi:10.57499/RESEARCH_2026_005); the ownership of the ALOS-2/PALSAR-2 and ALOS-4/PALSAR-3 data belongs to JAXA, and the interferograms themselves are not copied here. The ascending Sentinel-1D interferogram, given as its 2 km block medians with the recipe to order it again, contains modified Copernicus Sentinel data 2026, processed by ESA, and was processed by ASF DAAC HyP3 2026 using GAMMA software (doi:10.5281/zenodo.3962581). The daily GNSS solutions are those of the Nevada Geodetic Laboratory. The field observations draw on the surveys of PHIVOLCS, on the reconnaissance report of the GEER Association (Bektas et al., 2026, doi:10.18118/G6NM2F) and on the reports of the University of the Philippines NOAH team (doi:10.5281/zenodo.21989758 and doi:10.5281/zenodo.21988216). The earthquake solutions are those of the USGS and of the Global CMT Project. The depth grids of the model are built from the GEBCO 2026 grid (doi:10.5285/4f68d5c7-45eb-f999-e063-7086abc036fa) and from the national bathymetry BATNAS v1.5 of the Geospatial Information Agency of Indonesia, and the strait is compared in GEBCO 2025 (doi:10.5285/37c52e96-24ea-67ce-e063-7086abc05f29) and GEBCO 2026. Each folder README names the sources of its own files.

The tsunami simulations were computed with JAGURS, release V0704 of JAMSTEC (Baba et al., 2015, doi:10.1007/s00024-015-1049-2), whose source code is not copied here, and the comparison of codes uses COMCOT (Wang, 2011) and GeoClaw (Berger et al., 2011, doi:10.1016/j.advwatres.2011.02.016).

## Requirements

Python 3.14 with the libraries of `requirements.txt` (numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, matplotlib 3.11.2, obspy 1.5.2, pyrocko 2026.11.20, cutde 26.3.6, clarabel 0.11.1, xarray 2026.12.0, netCDF4 1.7.5.1, pillow 13.0.0 and lxml 6.2.1). The figure scripts set their labels with LaTeX when a LaTeX installation with the Latin Modern fonts is found, and with the fonts of matplotlib otherwise, or when `FIGURE_USETEX=0` is set; two of them embed their fonts with `pdftocairo` of Poppler. A few computations need a C++17 compiler (`g++`), the rebuilding of the radar reduction needs the GDAL utilities, and new tsunami simulations need JAGURS V0704 with MPI and NetCDF-Fortran (`model/README.md`). Ordering the full-resolution Sentinel-1D interferogram again needs the package `hyp3_sdk` and a free NASA Earthdata account (`geodesy/README.md`). The Makefiles take the interpreter from the variable `PYTHON`, for instance `make figures PYTHON=.venv/bin/python`, and run every computation with one thread at a low priority.

## How to cite

The article is under review:

D. Dutykh and A. Rashidi, The tsunami of the 7 June 2026 Mw 7.8 Sarangani earthquake: basin modes, ridge-trapped waves and limits on southern rupture, submitted for publication (2026).

Until it is published, please cite the codes and the data through their Zenodo record:

D. Dutykh and A. Rashidi, The tsunami of the 7 June 2026 Sarangani earthquake: codes and data, version 1.1.1, Zenodo (2026), doi:10.5281/zenodo.25393379.

https://doi.org/10.5281/zenodo.25393379

The DOI 10.5281/zenodo.25386762 gathers every version of the record and leads to the latest.

The button "Cite this repository" in the right-hand column of this page gives the same reference, read from `CITATION.cff`.

## Licence

The codes and the data produced by the authors are distributed under the GNU Lesser General Public License, version 2.1 (`LICENSE`). The observations and products of the agencies named above keep their own terms of use, and they are credited where they are used.
