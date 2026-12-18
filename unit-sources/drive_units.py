# Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Prepare the two-grid cases and optionally run JAGURS V0704, one case at a time."""

import argparse
from pathlib import Path
import os
import shutil
import subprocess

from contract import RECEIVERS
from units import GAUGES, HERE, RUNS, UNITS, prepare


def complete(folder, reciprocal):
    """Check the last half-step at every gauge before skipping a case."""
    for gauge in GAUGES:
        file = folder / f"tgs{int(gauge['id']):06d}"
        if not file.is_file() or file.stat().st_size < 256:
            return False
        with file.open("rb") as f:
            f.seek(-256, os.SEEK_END)
            row = f.read().splitlines()[-1].split()
        if len(row) < 5 or row[0] != b"step=18001" or row[1] != b"t=":
            return False
        try:
            last = float(row[2])
        except ValueError:
            return False
        if last != 9000.5:
            return False
    if reciprocal:
        return all((folder / f"SD02.{k*60:08d}.grd").is_file() for k in range(1, 301))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*", type=int, help="Unit or receiver IDs, default all")
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--reciprocal", action="store_true", help="Impulse at each receiver")
    parser.add_argument("--run", action="store_true", help="Launch four MPI ranks with mpirun")
    args = parser.parse_args()
    cases = RECEIVERS if args.reciprocal else UNITS
    ids = {int(r["id"]) for r in cases}
    if set(args.ids) - ids:
        parser.error("Unknown source or receiver ID")
    if args.run:
        executable = shutil.which(os.environ.get("JAGURS", "jagurs"))
        if not executable or not shutil.which("mpirun"):
            parser.error("Set JAGURS to the executable and ensure mpirun is on PATH.")
        executable = str(Path(executable).resolve())
    count = 0
    for row in cases:
        i = int(row["id"])
        if args.ids and i not in args.ids:
            continue
        folder = args.runs / (row["label"] if args.reciprocal else f"u{i:03d}")
        if complete(folder, args.reciprocal):
            continue
        prepare(folder, row, args.reciprocal)
        if args.run:
            print(f"Running {folder.name}", flush=True)
            with (folder / "jagurs.log").open("w") as log:
                subprocess.run(["bash", HERE.parent / "model/run_case.sh", folder],
                               env=dict(os.environ, JAGURS=executable),
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            if not complete(folder, args.reciprocal):
                raise RuntimeError(f"Incomplete output from {folder}")
        count += 1
    action = "Ran" if args.run else "Prepared"
    print(f"{action} {count} cases. Complete cases were skipped.")


if __name__ == "__main__":
    main()
