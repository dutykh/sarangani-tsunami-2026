# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

PYTHON ?= python3
export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export PYTHONDONTWRITEBYTECODE = 1
RUN = nice -n 15 $(PYTHON)

.PHONY: tables figures reproduce check cases prepare direct reciprocal pack contract repack

tables:
	$(RUN) table_reciprocity.py
	$(RUN) table_limits.py

figures:
	@echo "The unit-source comparisons are numerical. Use make tables."

check:
	$(RUN) reciprocity.py

cases:
	$(RUN) check_cases.py

reproduce: tables check cases
	$(RUN) instruments.py
	cmp data/clock.csv results/clock.csv
	$(RUN) okada85.py

prepare:
	$(RUN) drive_units.py
	$(RUN) drive_units.py --reciprocal

# Only these two targets launch JAGURS.
direct:
	$(RUN) drive_units.py --run

reciprocal:
	$(RUN) drive_units.py --reciprocal --run

pack:
	$(RUN) pack_units.py

contract:
	$(RUN) contract.py

repack: pack contract
	$(RUN) reciprocity.py --responses results

