# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Gaussian basis on the wet SD02 nodes and latitude-clipped integration weights."""

from functools import lru_cache
import numpy as np
from records import DATA, read

SOURCES = read("gaussians")
BOX = (124.3, 126.0, 4.2, 6.5)


@lru_cache(None)
def grid():
    with np.load(DATA / "ocean.npz") as f:
        return f["lon"], f["lat"], f["wet"]


@lru_cache(None)
def ridge_axis():
    r = read("ridge")
    return r.lat.to_numpy(), r.lon.to_numpy()


def weights(x, y):
    # Area of the latitude strip, in square kilometres, on the solver sphere.
    ds = np.deg2rad(y[1] - y[0])
    return 6371.0**2 * np.deg2rad(x[1] - x[0]) * 2 * np.sin(ds / 2) * np.cos(np.deg2rad(y))[:, None]


def cut(x, y, box=BOX):
    a, b, c, d = box
    return (
        slice(*np.searchsorted(y, [c - 1e-7, d + 1e-7])),
        slice(*np.searchsorted(x, [a - 1e-7, b + 1e-7])),
    )


def cropbox():
    x, y, h = grid()
    j, i = cut(x, y)
    return x[i], y[j], h[j, i]


def bumps(x, y, which=None):
    # Match the original 111.195 km/degree convention, including the latitude of each centre.
    src = SOURCES if which is None else SOURCES.set_index("id").loc[list(which)]
    ax = 111.195 * np.cos(np.deg2rad(src.lat.values))
    U = np.exp(-((((x[None, :] - src.lon.values[:, None]) * ax[:, None]) / 12.0) ** 2))
    V = np.exp(-((((y[None, :] - src.lat.values[:, None]) * 111.195) / 12.0) ** 2))
    return U, V


def bump_field(x, y, coef, which=None):
    u, v = bumps(x, y, which)
    return (v.T * coef) @ u
