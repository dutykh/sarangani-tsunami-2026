# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

PYTHON ?= python3
export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export PYTHONDONTWRITEBYTECODE = 1
RUN = nice -n 15 $(PYTHON)

.PHONY: figures tables reproduce maxima

figures:
	$(RUN) fig_S3_nearfield.py

tables:
	$(RUN) table_western.py

maxima:
	$(RUN) nearfield.py
	cmp data/nearfield_maxima.csv results/nearfield_maxima.csv
	$(RUN) locations.py
	cmp data/locations.csv results/locations.csv

reproduce: maxima figures tables
