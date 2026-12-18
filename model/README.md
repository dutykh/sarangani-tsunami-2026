<!-- Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
Author: Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE. -->
# Tsunami propagation on the Sarangani grids

The nonlinear shallow-water calculations in “Tectonic setting, earthquake solutions and numerical setup” follow the wave from its source near Mindanao into the bays where sea level was measured. A change of one or two cells can turn a pier into a dry point or isolate it in a pond. The tests here reproduce the site choices in “Model gauge points and bathymetric corrections” in the Supporting Information. The source fields, recorded gauge series and plots are in [sources](../sources/README.md).

The grid files and gauge archives belong to the full Zenodo distribution. The gauge table can be printed from the small files alone. Run the commands below in this folder. The default interpreter is `python3` and can be chosen with `make tables PYTHON=python3`.

| Command | What it produces | Approximate elapsed time |
| --- | --- | --- |
| `make tables` | The 19 locations, depths and corrections on screen and in `results/table_si_gauges.txt` | 0.02 s |
| `make reproduce` | The grid, gauge and case checks, then the table | 1 s |
| `make case CASE=double` | A self-contained input directory `runs/double` for the joint two-fault model | Under 1 s |
| `make smoke` | A six-grid run for 600 s of simulated time and a comparison with the first 1,501 recorded steps at 46 gauges | About 2 min on four MPI ranks |
| `make run CASE=long` | A new four-hour simulation of the continued plane in `runs/long` | Allow roughly 1 to 2 h on four MPI ranks |
| `make figures` | A pointer to the waveform plots in `sources` | No calculation |

The estimate for a four-hour run depends on processor speed and system load. The short run gives a local timing. The two simulation targets require JAGURS. The other targets use Python with NumPy and SciPy. The default reproduction checks all inputs without launching MPI.

## Depth, registration and resolution

The six grids use the classic GMT netCDF layout. The variables `x_range` and `y_range` give inclusive longitude and latitude limits in degrees. The variable `dimension` gives the numbers of nodes in longitude and latitude. The one-dimensional array `z` runs west to east along rows from north to south. Depth is positive down in metres, so a negative value denotes land. The grids have nodes on their boundaries. Every third node in either direction coincides with a node of the parent grid.

| Depth file | Parent | Nodes, east × north | Longitude °E | Latitude °N | Spacing and region |
| --- | --- | --- | --- | --- | --- |
| `grids/bathy.SD01.grd` | Outer domain | 1201 × 1201 | 120–135 | 0–15 | 45″, deep ocean |
| `grids/bathy.SD02.grd` | SD01 | 841 × 1729 | 123.5–127 | 0.8–8 | 15″, source region |
| `grids/bathy.SD03.grd` | SD02 | 253 × 253 | 125.4–125.75 | 3.4–3.75 | 5″, Talengen |
| `grids/bathy.SD04.grd` | SD02 | 253 × 217 | 125–125.35 | 1.25–1.55 | 5″, Bitung and Kema |
| `grids/bathy.SD05.grd` | SD02 | 685 × 1009 | 125.3–126.25 | 5.9–7.3 | 5″, Davao Gulf |
| `grids/bathy.SD06.grd` | SD02 | 937 × 649 | 123.95–125.25 | 5.75–6.65 | 5″, Moro Gulf coast |

Amin Rashidi prepared SD01 from the [GEBCO 2026 grid](https://doi.org/10.5285/4f68d5c7-45eb-f999-e063-7086abc036fa) of the GEBCO Bathymetric Compilation Group. The numerical setup in the article identifies this grid as [GEBCO 2025](https://doi.org/10.5285/37c52e96-24ea-67ce-e063-7086abc05f29). The actual depths distinguish the editions. At all 14 nodes in the Pakiputan Strait overlap, the 3 × 3 means of the 2026 depths reproduce SD01 at its stored precision. At 125.6625° E and 7.1125° N the 2026 mean gives 4.86 m of land, whereas the 2025 mean gives 8.47 m of water. The wider comparison against `../unit-sources/data/bathy.SD02.grd` covers 160,425 interior nodes of SD01. The largest discrepancy before conversion to single precision is 0.22 mm. The strait comparison uses `../strait/data/nodes.csv`.

The regional and coastal grids come from the Indonesian National Bathymetry compilation [BATNAS](https://tanahair.indonesia.go.id/) of Badan Informasi Geospasial. The grid description specifies BATNAS v1.5, averaged 3 × 3 for SD02, and 5″ nests for SD03 to SD06. The headers identify BATNAS and the spacings. They omit the edition and the order of averaging and resampling. Averaging the delivered 5″ nests directly would change SD02, with median absolute differences of 0.36 to 0.51 m and local differences up to 22.86 m. The simulations read the stored grids at each level. The 15″ grid used for the linear Gaussian unit sources has different bathymetry, as described in [strait](../strait/README.md).

## Gauge positions

| Path | Contents and units |
| --- | --- |
| `gauges/gauges_original.txt` | The original 19 points in degrees north and east with integer identifiers |
| `gauges/gauges_corrected.txt` | The 22 points after seven moves and three additions |
| `gauges/gauges_original_and_corrected.txt` | Both sets, with 2000 added to each corrected identifier |
| `gauges/gauges_best.txt`, `gauges/gauges_joint.txt` | The 21 and 58 points used for the KK best plane and the earlier joint source |
| `gauges/gauges_codes.txt`, `gauges/gauges_codes_outer.txt` | The 46 and 24 points of the six-grid and two-grid code comparisons |
| `gauges/gauge_corrections.csv` | Original and corrected coordinates in degrees, depths in m, distances in km and reasons |
| `results/talengen.csv`, `results/pond_after_displacement.csv` | Pond size in nodes, sill height in m, connected node location in degrees, depth in m and pier distance in km |
| `results/strait_depths.csv` | Depths in m positive down for the two GEBCO editions and SD01 |
| `table_si_gauges.py`, `check_grids.py` | Print the table and independently test geometry, water connectivity, depths, distances and displacements |

Each text file starts with the number of entries. Each entry gives latitude, longitude and identifier, followed by an optional comment. The nearest model node on the finest enclosing grid supplies the record. A dry node may record motion of the ground. Its value cannot be interpreted as a water level.

The [IOC Sea Level Station Monitoring Facility](https://www.ioc-sealevelmonitoring.org/) supplies the radar positions. The Indonesian locations also use [BMKG InaTSP bulletin 4](https://rtsp.bmkg.go.id/publicdetail.php?eventid=20260608014900) and [NOAA NCEI tsunami event 6173](https://www.ngdc.noaa.gov/hazel/view/hazards/tsunami/event-more-info/6173), which places Paleleh at 1.045° N. The original gauge list includes the Philippine Institute of Volcanology and Seismology sites and a reference point at Glan.

At Talengen the nearest wet cell to the pier belongs to a 26-cell pond. The connectivity test joins nodes sharing an edge and raises a uniform water level until a path reaches the edge of SD03. The first connection is at 2.226 m above still water. The sill stays above 2.21 m after each of the ten static displacement fields. The nearest connected wet point is 0.935 km away in 3.419 m of water. Requiring a depth ⩾ 5 m selects gauge 101, 1.089 km away in 6.352 m of water. The original point 1 lies in 16.39 m of water. At Davao the dry radar position is retained as a control, with gauge 102 in 34.93 m of water. The corresponding wet companions in the combined file are 2101 and 2102. Gauge 124 is the Paleleh wet companion.

## JAGURS settings and build

The calculations use JAMSTEC's [JAGURS-D V0704](https://github.com/jagurs-admin/jagurs/tree/JAGURS-D_V0704), with two-way nesting as described by [Baba and colleagues](https://doi.org/10.1007/s00024-015-1049-2). Obtain this release separately. A GNU build needs GNU Make, GNU Fortran, a C compiler, Open MPI including its Fortran interface, the netCDF C and Fortran libraries, FFTW3 and PROJ. In the release's `src` directory, set the following variables in `Makefile.gfortran`. The example assumes that the libraries are on the compiler's search path. Set `NETCDF`, `PROJ_DIR` and `FFTW3_INCLUDE_DIR` to the corresponding installation prefixes and include directory if they differ.

```make
FC = mpif90
CC = gcc
NETCDF = $(shell nf-config --prefix)
PROJ_DIR = $(shell pkg-config --variable=prefix proj)
FFTW3_INCLUDE_DIR = $(shell pkg-config --variable=includedir fftw3)
CFLAGS = -g -I$(PROJ_DIR)/include
BASE = -cpp -fallow-invalid-boz -ffree-line-length-none
FFTW3_LIB = -lfftw3
OPT = -O2 -fopenmp -I$(FFTW3_INCLUDE_DIR)
LIBS = -lnetcdff -lnetcdf -lproj $(FFTW3_LIB) -lm
PREC = REAL_DBLE
MPI = ON
USE_ALLTOALLV = ON
TIMER = DETAIL
CONV_CHECK = ON
ONEFILE = ON
PROJ9 = ON
```

Build in that directory with `make -f Makefile.gfortran` and set `export JAGURS="$PWD/jagurs"` before returning to this folder. If the executable is on the search path, the default name `jagurs` suffices.

| Path | Contents and units |
| --- | --- |
| `settings/gridfile.dat` | Domain, parent, equation flag, depth file and displacement list on each line |
| `settings/disp.SD01.list` to `settings/disp.SD06.list` | Paths to the single static displacement on each domain, in m positive up |
| `settings/tsun.par` | Solver parameters, including time in s and Manning roughness in s m⁻¹ᐟ³ |
| `build_case.py` | Copy one input set into an empty directory |
| `run_case.sh` | Set one thread per MPI rank, raise the stack limit and run the two by two decomposition |
| `check_run.py` | Compare time in s, surface elevation in m and horizontal volume fluxes per unit width in m²/s against `../sources/comparison/jagurs.zip` |

All grids solve the nonlinear shallow-water equations on the sphere. The nonlinear routine in V0704 uses an Earth radius of 6,371 km and gravity of 9.8 m/s². The water thickness is the sum of the local depth and surface elevation, with depth adjusted for the moving seabed. The solver applies the static field over 0.8 s, in two 0.4 s time steps. The signs of `cf=-0.025` and `cfl=-0.025` select Manning friction with coefficient 0.025 on sea and land. Coriolis acceleration and dispersive terms are off. The `min_depth` setting belongs to the inactive dispersive calculation. The outer absorbing layer has 20 nodes in each direction and `apara=0.055`. The propagation step is common to all levels, with nonlinear flag 0 and `c2p_all=1`. The solver records the 0.01 m arrival threshold independently of the thresholds used to compare waveforms. The switches `hzdisp_effect` and `apply_kj_filter` are off. The joint source files already include horizontal advection of the sloping bed.

## Prepare and run a case

Choose a case name from `USGS_v1`, `KK_USGSGRID`, `KK_BEST`, `KK_S4`, `USGS_v2`, `USGS_v2_2grids`, `joint_two_faults`, `double`, `bend`, `long` and `long_north`. The two-grid control retains just SD01 and SD02. The default layout reproduces the gauge identifiers for the corresponding recorded run. The bent source is available as a separate prediction experiment. Its displacement grids are included and no gauge series was archived for it.

The following commands are equivalent to `make smoke` and can be run separately. Choose a fresh output directory on each run. The terminal time in the parameter file is 600 s. This release also writes the next 0.4 s sample.

```sh
python3 build_case.py double --out runs/double_600s --seconds 600
bash run_case.sh runs/double_600s
python3 check_run.py double runs/double_600s
```

The full duration is 14,400 s. The case builder accepts `--gauges corrected` or `--gauges original_and_corrected` for site tests, `--vertical` for the vertical-only controls of the four final models, and `--disp-dir` for another folder containing files named `disp.SD01.000.grd` through `disp.SD06.000.grd`. An alternative output directory can also be supplied with `make run CASE=double OUT=runs/second_double`. Each output `tgs000001`, `tgs000002` and so on has a header identifying the node, followed by time, elevation and two flux components. The maximum-elevation grids have names such as `SD03.zmax.grd`.

The portable cases use four MPI ranks. The earlier archived calculations used different decompositions, while the final six-grid cases used the same two by two decomposition. The full-duration settings are identical for propagation. The earlier `joint_two_faults` run also wrote restart files and used a longer map interval. To check a new four-hour run, use `python3 check_run.py double runs/double --seconds 14400` with the case name and directory of that run. The comparison uses an absolute tolerance of 10⁻⁸ in the native output units. The recorded 600 s comparison reproduced every saved elevation and flux at all 46 gauges exactly.
