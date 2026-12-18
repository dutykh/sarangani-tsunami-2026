# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Retain vertical SD02 displacement over the source box with interpolation margins."""

import argparse
from common import MODELS, ROOT, WORK, gmtgrid, np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "files",
        nargs="*",
        default=[
            ROOT.parent / "sources" / "early" / name / "disp.multrupt" / "disp.SD02.000.grd"
            for name in MODELS
        ],
        help="SD02 displacement grids, in order " + ", ".join(MODELS),
    )
    parser.add_argument("--output", default=WORK / "uplift.npz")
    args = parser.parse_args()
    if len(args.files) != 4:
        parser.error("Provide either all four files or none")
    data = {}
    for name, path in zip(MODELS, args.files):
        x, y, u = gmtgrid(path)
        a = (x > 123.99) & (x < 126.51)
        c = (y > 4.19) & (y < 6.71)
        if data:
            np.testing.assert_array_equal(x[a], data["lon"])
            np.testing.assert_array_equal(y[c], data["lat"])
        data.update(lon=x[a], lat=y[c])
        data[name] = u[np.ix_(c, a)]
    np.savez_compressed(args.output, **data)


if __name__ == "__main__":
    main()
