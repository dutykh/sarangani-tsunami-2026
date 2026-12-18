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

OBS_WORK ?= $(CURDIR)/work
export OBS_WORK
.PHONY: figures tables reproduce check series inventory records pressure clocks early spectra picks survey map-data test-download

figures:
	$(RUN) fig_map.py
	$(RUN) fig_records.py

tables:
	$(RUN) table_observations.py
	$(RUN) table_gnss.py
	$(RUN) table_surveytide.py

series:
	$(RUN) scripts/series.py

test-download:
	$(RUN) scripts/fetch.py --test

inventory:
	$(RUN) scripts/fetch.py --offline

records: inventory
	$(RUN) scripts/records.py

clocks: records
	$(RUN) scripts/clocks.py
	$(RUN) scripts/diagnostics.py
	$(RUN) scripts/seismic.py

early: records
	$(RUN) scripts/early.py

pressure: records
	$(RUN) scripts/dart.py
	$(RUN) scripts/regional_pressure.py

spectra: pressure
	$(RUN) scripts/periods.py
	$(RUN) scripts/dart_spectrum.py

picks: clocks early spectra
	$(RUN) scripts/screen.py
	$(RUN) scripts/picks.py
	$(RUN) scripts/observations.py
	$(RUN) scripts/export.py

survey: records
	$(RUN) scripts/tides.py
	$(RUN) scripts/pgen.py

map-data:
	$(RUN) scripts/map_depths.py

reproduce: picks survey map-data
	$(RUN) scripts/verify.py
	$(RUN) scripts/compare_results.py results "$(OBS_WORK)"

check:
	$(RUN) scripts/verify.py
	$(RUN) scripts/compare_results.py results "$(OBS_WORK)"
