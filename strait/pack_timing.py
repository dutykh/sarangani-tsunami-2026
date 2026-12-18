# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Retain the unfiltered records at Davao used for the timing tests."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import zipfile

import numpy as np

from controls import CASES, RUNS, SOURCES
from depths import DATA, RESULTS

COMPARISON = SOURCES / "comparison"
sys.path.insert(0, str(COMPARISON))
import compare_features as cf

NESTED = ("USGS_v2", "double", "KK_USGSGRID", "long", "long_north")


def add(records, key, text, horizon_min):
    t, z, depth, _ = cf.decode_tgs(text)
    n = int(np.rint(horizon_min * 60. / t[0]))
    if not np.all(np.isfinite(z[:n])):
        raise ValueError(f"Invalid surface elevation in {key}")
    np.testing.assert_allclose(t[:n], np.arange(1, n+1) * t[0], rtol=0, atol=1.e-6)
    records[key + "_m"] = z[:n]
    records[key + "_dt_s"] = t[0]
    records[key + "_depth_m"] = depth


def controls(runs, out):
    records = {}
    for case in CASES:
        add(records, case, (runs / case / "tgs000002").read_text(), 80)
    np.savez_compressed(out, **records)


def others(out):
    records = {}
    with zipfile.ZipFile(COMPARISON / "jagurs.zip") as archive:
        for name in NESTED:
            add(records, name, archive.read(f"{name}/tgs000002").decode(), 150)
            folder = f"early/{name}" if name in ("USGS_v2", "KK_USGSGRID") else f"final/{name}/vertical"
            records[name + "_uplift_m"] = cf.uplift_from_grids(SOURCES / folder / "disp.multrupt")["Davao"]
        for name in ("double", "USGS_v2"):
            add(records, name + "_402", archive.read(f"{name}/tgs000402").decode(), 80)
    with zipfile.ZipFile(COMPARISON / "other_codes.zip") as archive:
        prefix = "comcot/USGS_v2_static/"
        t = np.loadtxt(archive.open(prefix + "time.dat"))
        z = np.loadtxt(archive.open(prefix + "ts_record0002.dat"), usecols=0)
        np.testing.assert_array_equal(t, np.arange(len(z)))
        records["COMCOT_m"] = z[:4801]
        records["COMCOT_dt_s"] = t[1]
    np.savez_compressed(out, **records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=Path, nargs="?", const=RUNS,
                        help="Pack the eight two-grid cases, optionally from another folder")
    parser.add_argument("--check", action="store_true", help="Verify the retained samples without saving a second copy")
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    name = "controls.npz" if args.controls is not None else "other_runs.npz"
    with TemporaryDirectory() as tmp:
        output = (Path(tmp) if args.check else RESULTS) / name
        if args.controls is not None:
            controls(args.controls, output)
        else:
            others(output)
        if args.check:
            with np.load(output) as new, np.load(DATA / name) as saved:
                if set(new.files) != set(saved.files):
                    raise ValueError("The arrays in the two archives differ")
                for key in new.files:
                    np.testing.assert_allclose(new[key], saved[key], rtol=0., atol=1.e-12)
            print(f"Verified all arrays in {name}.")
