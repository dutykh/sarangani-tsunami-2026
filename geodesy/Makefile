# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

PYTHON ?= python3
FK ?= st_fk
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export PYTHONDONTWRITEBYTECODE := 1
RUN = nice -n 15 $(PYTHON)

.NOTPARALLEL:
.PHONY: all figures tables reproduce check land search bounds coast resolution \
        responses seabed regional validation joint capped surface fits radar layers \
        sentinel1 sentinel1-water sentinel1-blocks

all: figures tables

figures:
	$(RUN) fig_radar.py
	$(RUN) fig_landslip.py
	$(RUN) fig_surface.py
	$(RUN) fig_joint.py

tables:
	$(RUN) table_landmisfit.py
	$(RUN) table_landgeometry.py
	$(RUN) table_jointfinal.py

# The standard runs use the distributed Green functions and the reduced radar observations.
reproduce: check land search bounds coast resolution responses regional seabed validation fits surface joint capped sentinel1-water sentinel1 \
           figures tables

check:
	$(RUN) check.py

land:
	$(RUN) land.py

search:
	$(RUN) search.py

bounds:
	$(RUN) bounds.py

coast:
	$(RUN) coast.py

resolution:
	$(RUN) resolution.py

responses:
	$(RUN) wet_mask.py
	$(RUN) responses.py

seabed:
	$(RUN) seabed.py

regional:
	$(RUN) regional.py

validation:
	$(RUN) validation.py

fits:
	$(RUN) invert.py pair
	$(RUN) invert.py layered
	$(RUN) invert.py double
	$(RUN) invert.py double --north
	$(RUN) invert.py bend
	$(RUN) invert.py bend --north
	$(RUN) invert.py long
	$(RUN) invert.py long --north
	$(RUN) fit_surface.py

surface:
	$(RUN) surface.py

joint:
	$(RUN) joint.py

capped:
	$(RUN) joint.py --capped-nulls

# The ascending Sentinel-1D interferogram, from its recorded 2 km block medians.
sentinel1:
	$(RUN) sentinel1_summary.py

# The share of each of its blocks below sea level, from the depth grids of the model in the Zenodo archive.
sentinel1-water:
	$(RUN) sentinel1_water.py

# Optional inputs from GSI and the static FK program.
radar:
	@test -n "$(GSI)" || { echo 'Use make radar GSI=directory-with-the-ten-GeoTIFFs'; exit 1; }
	$(RUN) radar.py "$(GSI)"

layers:
	$(RUN) layers.py --fk "$(FK)"

# Optional input from ASF HyP3: the Sentinel-1D product, ordered and unpacked by sentinel1_hyp3.py.
sentinel1-blocks:
	@test -n "$(S1)" || { echo 'Use make sentinel1-blocks S1=directory-with-the-unpacked-HyP3-product'; exit 1; }
	$(RUN) sentinel1_blocks.py "$(S1)"
