#!/usr/bin/env python3
# Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public
# License, version 2.1; see LICENSE.
"""Order the ascending Sentinel-1D interferogram of the article from ASF HyP3 and download it.

The pair of track 69 (4 and 16 June 2026) is processed by HyP3 with the settings of the article: InSAR
GAMMA, 10 x 2 looks (40 m pixels), adaptive phase filter 0.6, no water mask, minimum cost flow unwrapping,
with the displacement maps and the look vectors. The job costs 15 of the free monthly HyP3 credits and takes
30 to 60 minutes; the product weighs about 0.7 to 1 GB. The script needs the package hyp3_sdk and a free
NASA Earthdata account, whose user name and password it asks for unless ~/.netrc holds them.

    python3 sentinel1_hyp3.py [DIR]      the product is unpacked into DIR, by default work/sentinel1

Then python3 sentinel1_blocks.py DIR remakes the 2 km block medians from the product.
"""
import sys
import zipfile
from pathlib import Path

import hyp3_sdk as sdk

REF = "S1D_IW_SLC__1SDV_20260604T095531_20260604T095601_003085_005566_3755"
SEC = "S1D_IW_SLC__1SDV_20260616T095531_20260616T095602_003260_005B2E_4D19"
HERE = Path(__file__).resolve().parent

target = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "work" / "sentinel1"
target.mkdir(parents=True, exist_ok=True)

hyp3 = sdk.HyP3(prompt=True)  # asks for the Earthdata login unless ~/.netrc has it
opts = dict(name="Sarangani_S1D_asc", looks="10x2", phase_filter_parameter=0.6, apply_water_mask=False,
            include_look_vectors=True, include_displacement_maps=True)
try:
    job = hyp3.submit_insar_job(REF, SEC, **opts)
except TypeError:  # earlier versions of hyp3_sdk name the displacement option differently
    opts.pop("include_displacement_maps")
    opts.pop("phase_filter_parameter", None)
    job = hyp3.submit_insar_job(REF, SEC, include_los_displacement=True, **opts)
print("Submitted:", job)
job = hyp3.watch(job)  # waits until the job has finished
for archive in job.download_files(target):
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            if member.startswith("/") or ".." in Path(member).parts:
                raise SystemExit(f"Unsafe path {member} in {archive}")
        zf.extractall(target)
    print(f"Unpacked {archive.name} into {target}")
