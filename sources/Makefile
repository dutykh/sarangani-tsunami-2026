# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
PYTHON ?= python3
export OMP_NUM_THREADS = 1
export OPENBLAS_NUM_THREADS = 1
export MKL_NUM_THREADS = 1
export PYTHONDONTWRITEBYTECODE = 1
RUN = nice -n 15 "$(PYTHON)"

.NOTPARALLEL:
.PHONY: features earthquake all figures tables reproduce comparison codes scores lags peak grids v2 elastic seabed

all: figures tables

figures:
	$(RUN) fig_threesources.py
	$(RUN) fig_final.py
	$(RUN) fig_S1_codes.py

tables:
	$(RUN) table_sources.py
	$(RUN) table_waves.py

reproduce: earthquake comparison codes scores lags peak tables figures

earthquake:
	$(RUN) earthquake.py

comparison:
	$(RUN) comparison/reduce.py

codes:
	$(RUN) comparison/compare_codes.py

scores:
	$(RUN) comparison/six_scores.py

lags:
	$(RUN) comparison/noaa_method_check.py
	$(RUN) comparison/whole_record.py

peak:
	$(RUN) seabed/peak.py

grids:
	$(RUN) seabed/joint_grids.py

v2:
	$(RUN) seabed/usgs_v2.py

elastic:
	$(RUN) seabed/elastic_grids.py

seabed: grids v2 elastic peak

SITES = DART=5,Talengen=1+101,Davao=2+102,Bitung=3
FEATURES = $(RUN) comparison/compare_features.py --archive

features:
	mkdir -p results
	$(FEATURES) --csv results/features_four_sources.csv \
		--run "KK all data" KK_S4 both early/KK_S4/disp.multrupt \
		--run "KK on USGS plane" KK_USGSGRID original KK_USGSGRID \
		--run "KK best plane" KK_BEST original KK_BEST \
		--run "USGS v1" USGS_v1 original USGS_v1
	$(FEATURES) --csv results/features_usgs_v2.csv \
		--run "USGS v2" USGS_v2 $(SITES) early/USGS_v2/disp.multrupt
	$(FEATURES) --csv results/features_final.csv \
		--run "Two faults" double $(SITES) final/double/vertical/disp.multrupt \
		--run "AR plane" long $(SITES) final/long/vertical/disp.multrupt \
		--run "AR north" long_north $(SITES) final/long_north/vertical/disp.multrupt \
		--run "KK USGS" KK_USGSGRID original KK_USGSGRID
