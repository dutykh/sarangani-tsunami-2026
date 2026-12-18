<!-- Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE. -->

# Western near-field gauges and Moro Gulf run-ups

A pier gauge measures sea level above the predicted tide. A survey can measure the highest wet mark reached on a beach. The two quantities can differ sharply when the inundated strip is much narrower than the model grid. The subsection “Western near field: gauges versus Moro Gulf run-ups” and the Supporting Information text “Western near-field gauges and Moro Gulf run-ups” compare the two types of evidence separately.

The left panel of [fig_S3_nearfield.pdf](../figures/fig_S3_nearfield.pdf) compares recorded maxima with the largest simulated sea level within 2 km in water 2 to 30 m deep. The right panel compares field run-ups with the largest nearshore sea level within 3 km. The model statistic in the right panel samples initially wet cells. It cannot resolve a wet mark tens of metres inland or supply a missing tidal reference.

## Reproducing the comparison

Run these commands here with GNU Make and Python with NumPy, SciPy, pandas and Matplotlib. Select an interpreter with `make PYTHON=python3 tables`. The figure uses the shared [plotting style](../style/).

| Command | Data required | Typical time and result |
| --- | --- | --- |
| `make figures` | Light | About 0.8 s with a warm font cache. Writes `../figures/fig_S3_nearfield.pdf`. |
| `make tables` | Light | About 0.3 s. Prints the twelve models, the observations and separate ranges for eight and twelve models in `results/table_western.txt`. |
| `make maxima` | Zenodo grids | About 0.7 s. Rebuilds `results/nearfield_maxima.csv` and `results/locations.csv` and compares both with the recorded tables. |
| `make reproduce` | Full archive | About 1.5–2 s. Performs the extraction, comparisons, figure and table without a new simulation. |

The command `python3 nearfield.py --runs data/maxima --grids ../model/grids --out results/nearfield_maxima.csv` takes about 0.5 s and permits alternative runs with the same grid geometry and directory names. The command `python3 locations.py` takes about 0.2 s and samples the agency coordinates separately.

## Files and units

| File | Contents | Units |
| --- | --- | --- |
| `data/sources.csv` | Twelve directory names, source descriptions and simulated durations | s |
| `data/sites.csv` | Fourteen comparisons, including both Kiamba positions, two Kalamansig gauge heights and nine field reports | Degrees east and north, m |
| `data/maxima/<directory>/SD02.zmax.grd`, `SD06.zmax.grd` | Maximum sea-surface elevation over each simulation, in Zenodo | m positive up |
| `../model/grids/bathy.SD02.grd`, `bathy.SD06.grd` | Initial depths of the shared six-grid model, in Zenodo | m positive down |
| `data/nearfield_maxima.csv` | All 168 source and site combinations, distance to water and the statistics below | m, km |
| `data/locations.csv` | Distance to water at Kiamba and the closest grid node at Kalamansig for each source, using PHIVOLCS coordinates | km, degrees, m |
| `nearfield.py`, `locations.py` | Spatial selection and reduction of the maximum-height grids | m, km |
| `table_western.py`, `fig_S3_nearfield.py` | Site comparisons and the two panels | m |

The figure uses five earlier sources, USGS v1, USGS v2 and three Kikuchi–Kanamori (KK) models, and three joint sources, the two faults, the continued plane and its northern part. The table also includes `two_fault`, `west_extended`, `east_centroid` and `fault_only`. In particular, `two_fault` is a geodetic source with an eight-hour duration. The joint source `final_double` and the other ten cases each span four hours. The ranges depend on the set of sources. At Kalamansig the eight plotted maxima span 0.572–1.083 m and the twelve span 0.572–1.482 m.

## Reading the spatial statistics

A site inside 123.95° to 125.25° E and 5.75° to 6.65° N uses the 5 arcsecond SD06 grid. Kinodalan and Gumasa fall outside and use 15 arcsecond SD02. Distances use 111.195 km per degree of latitude and the cosine of site latitude for longitude. The elevation in each grid cell has already been maximized over time. The median in the table is therefore a spatial median of cell maxima.

For each radius of 1, 2 and 3 km the columns beginning with `wet_max` use all initially wet cells. The columns beginning with `coast_max` restrict the search to nearshore water, and `coast_depth` gives the initial depth at the maximizing cell. The nominal 300 m coastal strip is approximated by looking for a dry cell within two indices in each direction on SD06 or one on SD02. This square neighbourhood admits diagonal distances greater than 300 m. The columns `gaugecell_max` and `gaugecell_median` use 2 ⩽ depth ⩽ 30 m at radii of 1 and 2 km. The column `nearest_wet_km` gives the minimum distance to any wet cell. A value of `NaN` means that no eligible cell was found.

The NCEI position used for Kiamba lies 3.363 km from the nearest wet node, and the PHIVOLCS coordinates give 3.009 km. The figure therefore centres the Kiamba search on the six-grid offshore point at 124.591667° E, 5.969444° N. The gauge comparison for Kalamansig uses a common 2 km neighbourhood for the PHIVOLCS maximum and NAMRIA crest. The table also shows the single cell nearest the PHIVOLCS position. The [model-free bathymetry comparison](../model-free/) gives the GEBCO 2025 and BATNAS differences on the Kiamba slope.

## Sources

The Philippine Institute of Volcanology and Seismology (PHIVOLCS), the National Mapping and Resource Information Authority (NAMRIA) and the NOAA National Centers for Environmental Information (NCEI) supply the gauge reports and locations. The field evidence includes [Bektaş and colleagues, GEER report 088, section 4.4](https://doi.org/10.18118/G6NM2F) and [Malaiba and colleagues (2026)](https://doi.org/10.5281/ZENODO.21988216). The coordinates in `sites.csv` are the sampling positions of the figure. Some are approximate and differ from the separate [agency and field records](../observations/data/field/). The General Santos entry is the 2.5 m reconnaissance report. The 2.4 m Calumpang mark used low water as its reference.

Denys Dutykh and Amin Rashidi computed the maximum-height fields with JAMSTEC JAGURS V0704 for USGS finite-fault solutions and the [alternative sources](../sources/). The regional and coastal grids use BATNAS from Indonesia's Geospatial Information Agency (BIG). The outer grid uses the GEBCO Bathymetric Compilation Group's [GEBCO 2025](https://doi.org/10.5285/37C52E96-24EA-67CE-E063-7086ABC05F29).
