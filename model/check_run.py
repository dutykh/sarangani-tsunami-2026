# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Compare a JAGURS run with the archived gauge files, including the final time step."""
import argparse
from pathlib import Path
import zipfile

import numpy as np

from build_case import HERE, CASES


def read(f, count=None):
    header = f.readline()
    values = np.loadtxt(f, usecols=(2, 4, 6, 8), max_rows=count, ndmin=2)
    return header, values


def check(case, folder, seconds):
    expected = int(seconds / .4 + .5) + 1
    with zipfile.ZipFile(HERE.parent / "sources" / "comparison" / "jagurs.zip") as archive:
        names = [Path(n).name for n in archive.namelist() if n.startswith(case+"/tgs")]
        if not names:
            raise ValueError(f"No gauge series archived for {case}")
        assert set(names) == {p.name for p in folder.glob("tgs??????")}
        errors = np.zeros(3)
        for name in names:
            with archive.open(case + "/" + name) as f:
                original, ref = read(f, expected)
            with (folder / name).open("rb") as f:
                header, trial = read(f)
            assert header == original and len(trial) == len(ref) == expected, name
            np.testing.assert_array_equal(trial[:, 0], ref[:, 0])
            errors = np.maximum(errors, np.abs(trial[:, 1:] - ref[:, 1:]).max(axis=0))
        print(f"{len(names)} gauges, {expected} steps, maximum absolute errors "
              f"in height {errors[0]:.6g} m, fluxes {errors[1]:.6g}, {errors[2]:.6g} m²/s")
        np.testing.assert_allclose(errors, 0, atol=1.e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[s for s in CASES if s != "bend"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seconds", type=int, default=600)
    args = parser.parse_args()
    check(args.case, args.folder, args.seconds)
