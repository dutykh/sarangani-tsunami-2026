# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

PYTHON ?= python3
export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export PYTHONDONTWRITEBYTECODE = 1
export MPLBACKEND = Agg
RUN = nice -n 15 $(PYTHON)

.NOTPARALLEL:

BASIN_WORK ?= $(CURDIR)/work
export BASIN_WORK
.PHONY: figures tables reproduce check gebco buchwald davao ridge transport airy prepare humps extract

figures:
	$(RUN) fig_davaomode.py
	$(RUN) fig_ridge.py

tables:
	$(RUN) table_modes.py

gebco:
	$(RUN) scripts/gebco_subset.py --tiles "$(BASIN_WORK)/tiles"

buchwald:
	$(RUN) scripts/buchwald.py

davao:
	$(RUN) scripts/davao_check.py
	$(RUN) scripts/davao_modes.py

ridge:
	$(RUN) scripts/ridge_checks.py
	$(RUN) scripts/ridge_modes.py

transport:
	$(RUN) scripts/ridge_transport.py

airy:
	$(RUN) scripts/ridge_airy.py

prepare:
	$(RUN) scripts/humps.py prepare

humps:
	$(RUN) scripts/humps.py analyse

extract:
	$(RUN) scripts/humps.py extract

reproduce: buchwald davao ridge transport airy prepare humps
	$(RUN) ../observations/scripts/compare_results.py results "$(BASIN_WORK)"

check:
	$(RUN) ../observations/scripts/compare_results.py results "$(BASIN_WORK)"
