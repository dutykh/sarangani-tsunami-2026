# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Check the case builder against separable Gaussians and the wet receiver volumes."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from contract import RECEIVERS, area, grid
from units import DEPTH, UNITS, prepare, read_grid


def check(folder, row, reciprocal):
    prepare(folder, row, reciprocal)
    for name, path in DEPTH.items():
        if not (folder / path.name).samefile(path):
            raise ValueError("Incorrect bathymetry link")
        x, y, z = read_grid(folder / f"disp/disp.{name}.grd")
        if reciprocal:
            if name == row["grid"]:
                volume = np.sum(z * area(x, y)) * 1.e6
                np.testing.assert_allclose(volume, float(row["volume_m3"]), rtol=1e-10)
            if np.any(z[grid(name)[2] <= 0.]):
                raise ValueError("Receiver impulse extends over land")
        else:
            k = 111.195 / float(row["radius_km"])
            v = np.exp(-((y - float(row["lat"])) * k)**2)
            u = np.exp(-((x - float(row["lon"])) * k * np.cos(np.deg2rad(float(row["lat"]))))**2)
            error = np.max(np.abs(z - np.outer(v, u)))
            if error > 3.e-8:
                raise ValueError(f"Gaussian error {error} m for unit {row['id']} on {name}")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        for row in UNITS:
            check(Path(tmp), row, False)
        for row in RECEIVERS:
            check(Path(tmp), row, True)
    print(f"Checked {len(UNITS)} Gaussian cases and {len(RECEIVERS)} wet receiver impulses on both grids.")
