# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

PYTHON ?= python3
export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export PYTHONDONTWRITEBYTECODE = 1
RUN = nice -n 15 $(PYTHON)

.PHONY: figures tables reproduce depths timing prepare simulate repack tide

figures:
	$(RUN) fig_strait.py

tables:
	$(RUN) table_strait.py

depths:
	$(RUN) depths.py
	cmp data/nodes.csv results/nodes.csv
	cmp data/patch.csv results/patch.csv
	cmp data/depths.csv results/depths.csv

tide:
	mkdir -p results
	grep -E '^sensor,|^davo_ra2,' ../observations/results/predicted_tidal_extrema_clocks.csv > results/tide.csv
	cmp data/tide.csv results/tide.csv

timing:
	$(RUN) davao_timing.py

reproduce: depths timing tables figures
	$(RUN) pack_timing.py --check

prepare:
	$(RUN) controls.py

# Only this target launches JAGURS.
simulate: prepare
	set -e; for case in frozen opening half_open outer outer04 nonlinear vertical v2_unit; do \
	    bash ../model/run_case.sh "runs/$$case" > "runs/$$case/jagurs.log" 2>&1; \
	done

repack:
	$(RUN) pack_timing.py --controls
	$(RUN) davao_timing.py --controls results/controls.npz
