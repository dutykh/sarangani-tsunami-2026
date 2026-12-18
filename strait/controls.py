# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Build two-grid controls for Davao with a fixed earthquake displacement field."""

import argparse
from pathlib import Path
import shutil

from depths import BATNAS, DEPTH, HERE, ROOT, patch, read_grid
from units import DATA, GAUGES, write_grid

RUNS = HERE / "runs"
CASES = ("frozen", "opening", "half_open", "outer", "outer04", "nonlinear", "vertical", "v2_unit")
SOURCES = ROOT / "sources"


def source_dir(name):
    if name == "v2_unit":
        return SOURCES / "early/USGS_v2/disp.multrupt"
    term = "vertical" if name == "vertical" else "combined"
    return SOURCES / f"final/double/{term}/disp.multrupt"


def prepare(folder, case):
    """Only gauge 2 is needed. Keep all 19 original unit-source gauge requests."""
    (folder / "disp").mkdir(parents=True, exist_ok=True)
    flag = int(case != "nonlinear")
    lines = []
    for grid in ("SD01", "SD02"):
        bathy = DEPTH[grid]
        if grid == "SD02" and case in ("outer", "outer04", "nonlinear", "vertical"):
            bathy = BATNAS / bathy.name
        target = folder / bathy.name
        if target.is_symlink():
            raise FileExistsError(f"Expected a local depth grid at {target}")
        if grid == "SD02" and case in ("opening", "half_open"):
            x, y, h = read_grid(bathy)
            outer = read_grid(BATNAS / bathy.name)[2]
            z = patch(x, y, h, outer, .5 if case == "half_open" else 1.)
            write_grid(target, x, y, z, case)
        else:
            shutil.copyfile(bathy, target)
        disp = f"disp/disp.{grid}.grd"
        shutil.copyfile(source_dir(case) / f"disp.{grid}.000.grd", folder / disp)
        (folder / f"disp.{grid}.list").write_text(f"./{disp}\n")
        lines.append(f"{grid} SD01 {flag} {bathy.name} disp.{grid}.list\n")
    (folder / "gridfile.dat").write_text("".join(lines))
    gauges = [f"{float(g['lat']):.6f} {float(g['lon']):.6f} {g['id']} #{g['name']}\n" for g in GAUGES]
    (folder / "gauges.txt").write_text(f"{len(gauges)}\n" + "".join(gauges))
    params = (DATA / "tsun.par").read_text().split("&params", 1)[1]
    if case != "v2_unit":
        params = params.replace("itmap=18010", "itmap=32000")
    if case not in ("outer", "v2_unit"):
        params = params.replace("tend=9000.0", "tend=4800.0")
    if case in ("outer04", "nonlinear"):
        params = params.replace("dt=0.5", "dt=0.4").replace("tau=1.0", "tau=0.8")
    (folder / "tsun.par").write_text("&params" + params)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    args = parser.parse_args()
    for name in CASES:
        prepare(args.runs / name, name)
    print(f"Prepared {len(CASES)} Davao controls.")
