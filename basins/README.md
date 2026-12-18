<!-- Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE. -->

# Basin normal modes and ridge-trapped waves

The large late waves at Davao and Talengen pose different physical questions. Davao rings at nearly the same period as the train grows. The Talengen crests draw closer together. A mode of Davao Gulf and the dispersive travel times of waves trapped on the Sangihe ridge account for these two features. The calculations here accompany “Basin normal modes and ridge-trapped waves” and the Supporting Information text “Finite-volume modal discretisation and single-hump ridge propagation”.

Run `make figures` in this folder to redraw `../figures/fig_davaomode.pdf` and `../figures/fig_ridge.pdf` from the recorded light files. The two figures take about two seconds with a warm font cache. Run `make tables` for the periods, amplitudes, speeds and arrival times in `results/table_modes.txt` in about 0.2 s. The calculations use NumPy and SciPy. The summary uses pandas, and the figures use Matplotlib, Latin Modern and `../style/house_style.py`. A LaTeX installation with Latin Modern gives the original Davao typography.

## Davao Gulf

A wet face of length ℓ between two cells at centre spacing δ carries a flux proportional to ghℓ/δ times the difference of surface elevations. The face depth h is the harmonic mean. Wet cells exchange no flux across dry faces. The southern boundary at 6.38° N is a nodal line. Dividing by the square roots of cell areas on either side of the stiffness matrix gives a symmetric eigenproblem for the squared angular frequencies. On the 15″ mesh there are 25,153 connected wet cells and 124 mouth cells. The grid takes every third point of SD05 and uses SD02 to complete the head of the gulf. The quarter-wave period 4L/√(gh) of a uniform closed-open channel checks the same operator.

The first three periods are 60.74, 43.08 and 28.24 min. Each shape is divided by its maximum absolute elevation and given positive sign at the gauge representative. In the third mode the absolute maximum lies in a cell only 0.168 m deep. Restricting the search to depths greater than 10 m gives a maximum of 0.362 at 3.46 km from the gauge. The representative 5–15 m cell has relative amplitude 0.347, while the area-weighted root mean square within 4 km is 0.301. These two measures respond differently to changes in the mesh.

The table script follows the largest local root mean square amplitude between 27 and 29 min across the nested-grid variants. This follows the oscillation as its mode number changes. Its period ranges from 27.69 to 28.74 min, including changes of mouth position and a 5 km end correction. The observed periodograms of the two consistent radar channels give 27.40 to 28.25 min across the three event windows. The reference window from 45 to 360 min has a local Rayleigh scale of 2.44 min.

## Ridge modes and the rectangular check

The transverse problem is −(ghφ′)′ + ghk²φ = ω²φ at along-ridge wavenumber k. The local group speed is (gk/ω) times the average depth weighted by φ². The programme solves the symmetric tridiagonal problem both at fixed k and at fixed ω. The two group speeds agree within 4.5 × 10⁻¹¹ m/s for the 14 comparisons at period 14 min. The independent symmetric stepped-ridge test gives relative frequency errors of 2.72 × 10⁻⁴, 6.79 × 10⁻⁵ and 1.70 × 10⁻⁵ at 1 km, 500 m and 250 m spacing.

For [Buchwald’s rectangular ridge](https://doi.org/10.1098/rspa.1969.0014), continuity of surface elevation and normal flux at both depth jumps gives the phase equation

> 2Ls = (n − 1)π + arctan(μ₁r₁/s) + arctan(μ₃r₃/s).

Here L is the half-width, s the transverse wavenumber above the crest, r₁ and r₃ the exterior decay rates and μⱼ = Hⱼ/H₂ the depth ratios. Expanding the tangent gives a product μ₁μ₃ in the determinant. The printed equation (2.6) on page 345 has μ₁μ₂. The two flank factors follow from the two flux conditions and reduce to the even and odd branches for equal exterior depths. With the depths 5, 2 and 4 km and width 200 km of Buchwald’s Figure 2, the first two minima occur at periods 27.5846 and 15.3895 min, with group speeds 132.7778 and 126.7725 m/s. A separate calculation sets the undefined μ₂ to one in the printed product, shifting the first minimum to 33.5829 min.

The Sangihe sections extend 55 km on either side of the axis with 100 km of constant-depth continuation on each open flank. A trapped mode has phase speed below the free long-wave speed on each connected open flank and at least half its squared amplitude within 35 km of the crest. An intervening island leaves the eastern branch towards Talengen. Along the selected path the programme integrates inverse group speed by trapezoidal quadrature down to 3.7° N. It then adds the φ²-weighted median of the GEBCO arrival times from that section to the port. The arrival is undefined for an incomplete path.

The figure shows the central calculation at 0.025° latitude spacing and 250 m transverse mesh together with the range across four samplings. The other three use 500 m spacing across the ridge and 0.05°, 0.025° or 0.0125° between sections. For three launch latitudes on two bathymetries and four samplings there are 2,496 successive slopes between 11.4 and 14 min. All are negative. This finite test supports ordinary dispersion in the observed band. It cannot exclude an extremum between sampled periods in every possible depth model.

## Files and units

| File | Contents and units |
| --- | --- |
| `data/gebco_15s.npy` | The complete archive includes the 4320 by 4320 array of signed elevations in m, positive up, covering 118° to 136° E and 2° S to 16° N. Cell centres are 118 + (i + ½)/240 in longitude and −2 + (j + ½)/240 in latitude, with rows increasing northward. |
| `data/ridge48.csv`, `data/ridge52.csv` | Six hours of nine-second JAGURS output for each initial Gaussian. The first column is time in s and all 41 station columns are elevations in m. |
| `results/davao_shapes.npz` | Coordinates `lon`, `lat` in degrees, connected mask `wet`, depth `depth_m`, dimensionless `phi` with axes mode, latitude, longitude, and 26 values of `period_min`. |
| `results/davao_modes.csv`, `davao_observed_spectrum.csv`, `davao_rectangular_check.csv` | Sensitivity to mesh, mouth and bathymetry, normalised amplitudes, observed peak periods and the channel test in min. |
| `results/buchwald_rectangular*.csv`, `buchwald_mu2.csv` | Determinant, finite-volume and alternative product results, periods in min, group speeds in m/s and wavelengths in km. |
| `results/ridge_profiles.csv`, `ridge_dispersion.csv`, `ridge_at_period.csv`, `ridge_sensitivity.csv`, `ridge_exact_check.csv` | Depth sections in m, periods in min, wavelengths in km, speeds in m/s and dimensionless comparisons. The column `order` starts at zero on each connected section. |
| `results/ridge_energy_times.csv`, `ridge_transport_*.csv` | Along-axis sampling and path sensitivity. Resolved lengths in km identify partially guided paths. Times are in min. |
| `results/ridge_airy_local_*.csv`, `ridge_airy_lowest.csv`, `ridge_airy_launch_minima.csv`, `ridge_airy_parameterization_check.csv` | Local curves, group-speed minima and the two spectral formulations. The column `mode` starts at one. |
| `results/ridge_airy_path_*.csv`, `ridge_airy_band_*.csv` | Integrated arrivals in min, section and mesh choices, local extrema of travel time and slopes in min per min. |
| `results/hump_geometry.csv`, `hump_talengen.csv` | Centre positions, depths in m, displaced volumes in km³ and times and heights at Talengen in min and m. |

The intermediate `work/ridge_mode_shapes.npz` holds `cross_km` and, for each section latitude formatted to five decimal places, `lat_<latitude>_row` and `lat_<latitude>_phi`. The former gives zero-based data rows of `ridge_dispersion.csv`. The latter gives the corresponding dimensionless shapes divided by their largest absolute values.

## Reproduction

Use the six shared `../model/grids/bathy.SD0*.grd` grids and the GEBCO subset from the complete archive. The three coastal comparison records are in `../observations/data/comparison`. The port approach uses the light `../model-free/results/talengen.npz` produced by `make -C ../model-free regional`. Run `make reproduce` for an offline calculation in about 79 s on one thread. It builds the two initial conditions, analyses the recorded propagation and compares all 26 recorded CSV and NPZ products. It leaves the full wave simulations as a separate optional step. The default output directory is `work/`. Set `BASIN_WORK` to an alternative absolute directory or `PYTHON` to the desired interpreter.

| Command | Calculation and approximate wall time |
| --- | --- |
| `make gebco` | Assemble nine GMT JPEG 2000 tiles of [GEBCO 2025](https://doi.org/10.5285/37c52e96-24ea-67ce-e063-7086abc05f29) into `data/gebco_15s.npy`, 3.3 s with local tiles. Missing tiles are downloaded from the GMT data server and checked against the original digests. This optional step requires Pillow with JPEG 2000 support. |
| `make davao` | Run the channel test, solve the seven gulf configurations and measure the observed spectra, 3 s. |
| `make buchwald` | Compare the analytical determinant with four transverse meshes and evaluate the alternative product, 0.35 s. |
| `make ridge` | Run the exact stepped-ridge test, then solve fixed-wavenumber sections and sensitivity tests, 3.3 s. |
| `make transport`, `make airy` | Test the section sampling in 5–6 s. Compute fixed-frequency curves, path times, monotonicity and launch minima in 63–69 s. |
| `make prepare`, `make humps` | Write both sets of initial grids and compute the wet volumes in 0.45 s. Read the recorded Talengen traces in 0.4 s. |
| `make extract`, `make check` | Read the native outputs of both optional simulations in 0.55 s. Compare calculated results with the recorded tables and arrays in under 1 s. |

## Single-hump propagation

The initial sea surface is exp[−(r/27 km)²] m in water and zero on land, with zero initial velocity and a fixed seabed. The great-circle distance r is measured from 125.645833° E, 4.8° N or 125.6125° E, 5.2° N. Integrating the discrete elevation against spherical cell areas on SD02 gives 2.28548 and 2.26346 km³. The Talengen companion is in 3.419 m of water on SD03. The 4 cm crossings occur at 24.60 and 29.25 min. The first crests occur at 29.7 and 34.2 min.

The integer-minute comparisons in the Supporting Information use the closest nine-second model samples, at 94.05 and 100.05 min. The southern hump gives +0.626 and −0.401 m, opposite in sign to the comparison trace at 94 and 100 min. The northern hump gives +0.182 and +0.174 m. The summary retains both the nearest samples and the linearly interpolated values. The comparison trace uses its own integer-minute grid and tide reduction. The preferred observations in `../observations` have extrema at 94.3 and 100.3 min.

To propagate the humps again, use JAMSTEC’s [JAGURS-D V0704](https://github.com/jagurs-admin/jagurs/tree/JAGURS-D_V0704) with the linear grid settings generated by `scripts/humps.py`, the shared BATNAS and GEBCO grids, and one MPI rank. The six-hour cases use a 0.3 s step on the finest grid with a sample every 30 such steps. Allow roughly two to two and a half hours per case, depending on hardware. Use a fresh output directory for a new run. The preparation command protects existing native gauge results. With the executable named `jagurs` on the search path and the default working directory, the commands are

```sh
make prepare
ulimit -s unlimited
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd work/runs/ridge48 && nice -n 15 mpirun -np 1 jagurs par=tsun.par)
(cd work/runs/ridge52 && nice -n 15 mpirun -np 1 jagurs par=tsun.par)
make extract
```

The reader checks gauge depths, step numbers, all 2,400 times and finite elevations before writing `work/series/`. The station identities and model cells are recorded in `../model-free/data/jagurs_stations.csv`. The positions of the original gauge observations come from the [IOC and VLIZ facility](https://doi.org/10.14284/482). The open-mouth boundary follows [Rabinovich’s discussion of harbour modes](https://doi.org/10.1142/9789812819307_0009). The depth-grid provenance and the propagation model are described in `../model`.
