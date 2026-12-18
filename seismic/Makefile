# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
PYTHON ?= python3
WORKERS ?= 2
DRAWS ?=
RUN = env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 nice -n 15 $(PYTHON)
LIMIT = $(if $(DRAWS),--draws $(DRAWS))
OPTIONS = --workers $(WORKERS) $(LIMIT)

.PHONY: figures tables process operators regional crossval joint diagnostics ensembles reproduce \
        verify regional-tests calibration tele-tests joint-tests downloads greens
.NOTPARALLEL:

figures:
	$(RUN) fig_nulltest.py
	$(RUN) fig_S2_late_energy.py

tables:
	$(RUN) table_models.py
	$(RUN) table_tests.py
	$(RUN) table_si_tele.py
	$(RUN) table_moment.py

process:
	$(RUN) process_regional.py

operators:
	$(RUN) operators.py

regional: operators
	$(RUN) regional.py

crossval: operators
	$(RUN) crossval.py

joint: operators
	$(RUN) joint.py

diagnostics:
	$(RUN) diagnostics.py

regional-tests: regional
	$(RUN) null_tests.py $(OPTIONS) --cases regional regional_r2truth

calibration: regional
	$(RUN) null_tests.py $(OPTIONS) --cases calibration_03 calibration_06 calibration_09

tele-tests: regional
	$(RUN) null_tests.py $(OPTIONS) --cases teleseismic_4_windows teleseismic_8_windows \
	    teleseismic_4_windows_22 teleseismic_4_windows_smooth

joint-tests: regional
	$(RUN) null_tests.py $(OPTIONS) --cases teleseismic_geodetic_4_windows teleseismic_geodetic_8_windows \
	    all_data_4_windows all_data_8_windows

ensembles: regional
	$(RUN) null_tests.py $(OPTIONS)

verify:
	$(RUN) verify.py $(LIMIT)

reproduce: process regional crossval joint diagnostics ensembles verify

downloads:
	$(RUN) download_regional.py

greens:
	$(RUN) syngine.py
