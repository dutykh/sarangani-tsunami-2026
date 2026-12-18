# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Compare the gridline SD02 depths with the four surrounding GEBCO pixels."""

import csv
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "unit-sources"))
from units import DEPTH, read_grid

DATA = HERE / "data"
RESULTS = HERE / "results"
BATNAS = ROOT / "model/grids"


def elevations():
    cells = pd.read_csv(DATA / "pakiputan_strait.csv")
    arrays = [cells.pivot(index="latitude", columns="longitude", values=f"GEBCO_{year}_m")
              for year in (2025, 2026)]
    if len(cells) != 216 or any(d.shape != (9, 24) or d.isna().any().any() for d in arrays):
        raise ValueError("Expected 9 by 24 pixels in each grid")
    return (arrays[0].columns.to_numpy(), arrays[0].index.to_numpy(),
            arrays[0].to_numpy(), arrays[1].to_numpy())


def mean4(elevation):
    """Change positive-up pixel elevations to positive-down depths at shared corners."""
    return -.25 * (elevation[1:, 1:] + elevation[1:, :-1]
                   + elevation[:-1, 1:] + elevation[:-1, :-1])


def patch(x, y, unit, outer, factor):
    columns = (x >= 125.625 - 1e-8) & (x <= 125.70 + 1e-8)
    rows = (y >= 7.075 - 1e-8) & (y <= 7.1375 + 1e-8)
    mask = rows[:, None] & columns
    if mask.sum() != 304:
        raise ValueError("Unexpected SD02 strait dimensions")
    return np.where(mask, np.where(outer > 0., factor * outer, outer), unit)


def nodes(grid):
    x, y, h = grid
    lon, lat, old, new = elevations()
    c = np.argmin(abs(x[:, None] - (lon[1:] + lon[:-1]) / 2.), axis=0)
    r = np.argmin(abs(y[:, None] - (lat[1:] + lat[:-1]) / 2.), axis=0)
    with (RESULTS / "nodes.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["lat", "lon", "unit_depth_m", "gebco2026_mean4_m", "tile_mean4_m"])
        newest, previous = mean4(new), mean4(old)
        for a, j in enumerate(r):
            for b, i in enumerate(c):
                writer.writerow([f"{y[j]:.4f}", f"{x[i]:.4f}", h[j, i], newest[a, b], previous[a, b]])


def sample():
    RESULTS.mkdir(exist_ok=True)
    unit = read_grid(DEPTH["SD02"])
    outer = read_grid(BATNAS / "bathy.SD02.grd")
    inner = read_grid(BATNAS / "bathy.SD05.grd")
    nodes(unit)
    x, y, h = unit
    np.testing.assert_array_equal(x, outer[0])
    np.testing.assert_array_equal(y, outer[1])
    opened = patch(x, y, h, outer[2], 1.)
    half = patch(x, y, h, outer[2], .5)
    changed = opened != h
    np.testing.assert_array_equal(changed, half != h)
    j, i = np.nonzero(changed)
    pd.DataFrame(dict(lon_deg=x[i], lat_deg=y[j], unit_m=h[changed], opening_m=opened[changed],
                      half_open_m=half[changed])).to_csv(RESULTS / "patch.csv", index=False, float_format="%.12g")
    sites = pd.read_csv(DATA / "survey.csv")
    for name, (xx, yy, z) in {"unit": unit, "SD02": outer, "SD05": inner, "opening": (x, y, opened),
                              "half_open": (x, y, half)}.items():
        sites[name + "_m"] = RegularGridInterpolator((yy, xx), z)((sites.lat, sites.lon))
    sites.to_csv(RESULTS / "depths.csv", index=False, float_format="%.12g")
    print(f"Compared {len(j)} modified nodes and {len(sites)} survey stations.")


if __name__ == "__main__":
    sample()
