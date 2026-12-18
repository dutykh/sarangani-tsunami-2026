# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Prepare a JAGURS run from the depth grids and a named displacement field."""
import argparse
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
SOURCES = HERE.parent / "sources"
EARLY = ("USGS_v1", "KK_USGSGRID", "KK_BEST", "KK_S4", "USGS_v2")
FINAL = ("double", "bend", "long", "long_north")
CASES = (*EARLY, "USGS_v2_2grids", "joint_two_faults", *FINAL)
GAUGES = {
    "USGS_v1": "original", "KK_USGSGRID": "original", "KK_BEST": "best",
    "KK_S4": "original_and_corrected", "joint_two_faults": "joint",
    "USGS_v2_2grids": "codes_outer",
}


def displacement(name, vertical=False):
    if name in FINAL:
        return SOURCES / "final" / name / ("vertical" if vertical else "combined") / "disp.multrupt"
    if name == "joint_two_faults":
        return SOURCES / name / "disp.multrupt"
    return SOURCES / "early" / name.removesuffix("_2grids") / "disp.multrupt"


def build(name, out, *, seconds=14400, gauges=None, disp_dir=None, vertical=False):
    """Copy the inputs so no solver can modify the shared grids."""
    settings = HERE / "settings"
    count = 2 if name.endswith("_2grids") else 6
    field = disp_dir or displacement(name, vertical)
    layout = gauges or GAUGES.get(name, "codes")
    inputs = {Path("gauges.txt"): HERE / "gauges" / f"gauges_{layout}.txt"}
    for i in range(1, count + 1):
        bathy = f"bathy.SD{i:02}.grd"
        listing = f"disp.SD{i:02}.list"
        grid = f"disp.SD{i:02}.000.grd"
        inputs[Path(bathy)] = HERE / "grids" / bathy
        inputs[Path(listing)] = settings / listing
        inputs[Path("disp.multrupt") / grid] = field / grid
    for p in inputs.values():
        if not p.is_file():
            raise FileNotFoundError(f"Missing input {p}. Use the full archive with the binary grids.")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose an empty case directory to avoid mixing outputs in {out}.")
    (out / "disp.multrupt").mkdir(exist_ok=True, parents=True)
    for local, src in inputs.items():
        shutil.copyfile(src, out / local)
    par = (settings / "tsun.par").read_text().replace("tend=14400.0", f"tend={seconds}.0")
    (out / "tsun.par").write_text(par)
    hierarchy = (settings / "gridfile.dat").read_text().splitlines(keepends=True)
    (out / "gridfile.dat").write_text("".join(hierarchy[:count]))
    print(f"{name}, {count} grids, {layout} gauges, {seconds} s in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=CASES)
    parser.add_argument("--out", type=Path, help="Empty directory, default runs/NAME under model")
    parser.add_argument("--seconds", type=int, default=14400, help="Duration in even seconds")
    parser.add_argument("--gauges", choices=sorted(set(GAUGES.values()) | {"codes", "corrected"}))
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--disp-dir", type=Path, help="Alternative folder of displacement grids")
    options.add_argument("--vertical", action="store_true", help="Use only uplift in a final source")
    args = parser.parse_args()
    if args.seconds <= 0 or args.seconds % 2:
        parser.error("Duration must be positive and divisible by the time step of 0.4 s.")
    if args.vertical and args.name not in FINAL:
        parser.error("The vertical controls belong to double, bend, long and long_north.")
    out = args.out or HERE / "runs" / args.name
    build(args.name, out, seconds=args.seconds, gauges=args.gauges,
          disp_dir=args.disp_dir, vertical=args.vertical)


if __name__ == "__main__":
    main()
