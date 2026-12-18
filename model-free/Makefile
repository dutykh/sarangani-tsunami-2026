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

TRAVEL_WORK ?= $(CURDIR)/work
export TRAVEL_WORK
.PHONY: figures tables reproduce check regional forward locate bathymetry spectra delay aftershocks

figures:
	$(RUN) fig_traveltime.py
	$(RUN) fig_spectra.py

tables:
	$(RUN) table_constraints.py

regional:
	$(RUN) scripts/travel_times.py test regional
	$(RUN) scripts/port.py

forward: regional
	$(RUN) scripts/crop_uplift.py
	$(RUN) scripts/travel_times.py forward
	$(RUN) scripts/travel_checks.py

locate: regional
	$(RUN) scripts/locate.py
	$(RUN) scripts/early_indonesia.py

bathymetry: regional
	$(RUN) scripts/bathy_time_sensitivity.py
	$(RUN) scripts/compare_bathymetry.py

spectra:
	$(MAKE) -C ../observations picks PYTHON="$(PYTHON)"
	$(RUN) scripts/spectra.py

delay:
	$(RUN) scripts/delay.py

aftershocks:
	$(RUN) scripts/aftershocks.py
	$(RUN) scripts/aftershock_gauges.py

reproduce: forward locate bathymetry spectra delay aftershocks
	$(RUN) ../observations/scripts/compare_results.py results "$(TRAVEL_WORK)"

check:
	$(RUN) ../observations/scripts/compare_results.py results "$(TRAVEL_WORK)"
