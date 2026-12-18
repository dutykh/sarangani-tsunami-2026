# Makefile of the codes and data of the paper
# "The tsunami of the 7 June 2026 Mw 7.8 Sarangani earthquake: basin modes, ridge-trapped waves and
# limits on southern rupture" by Denys Dutykh and Amin Rashidi.
# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public
# License, version 2.1; see LICENSE.
#
# From the light files of the repository, in a few minutes:
#   make figures      the 17 figures of the paper and of its Supporting Information, into figures/
#   make tables       the numbers of the tables of the paper, into the folders results/
# With the heavy files kept in the Zenodo record of the repository:
#   make data         fetch the heavy files and check them (python3 fetch_data.py)
#   make check        check the heavy files present against heavy-files.sha256
#   make reproduce    the computations behind the recorded results, folder by folder; the README of each
#                     folder gives its finer targets and their running times
#   make clean        remove the caches of Python; the data, the results and the figures stay
#
# PYTHON is the interpreter with the libraries of requirements.txt, for instance
#   make figures PYTHON=.venv/bin/python

PYTHON ?= python3
# Each folder runs its own Makefile, so a relative path to the interpreter is made absolute first.
PY := $(if $(findstring /,$(PYTHON)),$(abspath $(PYTHON)),$(PYTHON))
FOLDERS = observations model-free basins model sources geodesy unit-sources strait western seismic

.PHONY: help figures tables data check reproduce clean

help:
	@sed -n '8,20p' Makefile

figures:
	@for d in $(FOLDERS); do $(MAKE) --no-print-directory -C $$d figures PYTHON="$(PY)" || exit 1; done

tables:
	@for d in $(FOLDERS); do $(MAKE) --no-print-directory -C $$d tables PYTHON="$(PY)" || exit 1; done

data:
	$(PY) fetch_data.py

check:
	$(PY) fetch_data.py --check

reproduce:
	@for d in $(FOLDERS); do $(MAKE) --no-print-directory -C $$d reproduce PYTHON="$(PY)" || exit 1; done

clean:
	find . -name __pycache__ -type d -prune -exec rm -r {} +
