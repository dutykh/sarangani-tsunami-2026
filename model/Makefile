# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
PYTHON ?= python3
export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export PYTHONDONTWRITEBYTECODE = 1
RUN = nice -n 15 "$(PYTHON)"
CASE ?= double
SECONDS_MODEL ?= 14400
OUT ?= runs/$(CASE)
SMOKE_DIR ?= runs/double_600s
JAGURS ?= jagurs

.NOTPARALLEL:
.PHONY: all figures tables reproduce check case run smoke

all: tables

figures:
	@echo "The waveform figures are drawn by the sources folder."

tables:
	$(RUN) table_si_gauges.py

reproduce: check tables

check:
	$(RUN) check_grids.py

case:
	$(RUN) build_case.py "$(CASE)" --out "$(OUT)" --seconds "$(SECONDS_MODEL)"

run: case
	JAGURS="$(JAGURS)" bash run_case.sh "$(OUT)"

smoke:
	$(RUN) build_case.py double --out "$(SMOKE_DIR)" --seconds 600
	JAGURS="$(JAGURS)" bash run_case.sh "$(SMOKE_DIR)"
	$(RUN) check_run.py double "$(SMOKE_DIR)"
