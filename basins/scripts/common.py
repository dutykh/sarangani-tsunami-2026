# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Grids, distances, sampling and table output shared by the computations of the basin and ridge modes."""

import csv
import os
from pathlib import Path
import numpy as np
from scipy.io import netcdf_file
from scipy.interpolate import RegularGridInterpolator

R = 6371000.0
G = 9.81


def gmtgrid(p):
    """GMT classic netCDF grid (as read by JAGURS): longitudes, latitudes south to north, depths."""
    with netcdf_file(p, "r", mmap=False) as f:
        v = f.variables
        nx, ny = map(int, v["dimension"][:])
        x = np.linspace(*v["x_range"][:], nx)
        y = np.linspace(*v["y_range"][:], ny)
        z = v["z"][:].reshape(ny, nx)[::-1].astype(np.float32)
    return x, y, z


def globe(path):
    """GEBCO 2025 elevation (m, positive up) on 15 arcsecond pixels over 118-136 E, 2 S-16 N, rows south to north."""
    z = np.load(path, mmap_mode="r")
    if z.shape != (18 * 240, 18 * 240):
        raise ValueError(f"{path}: expected the 4320 by 4320 array of gebco_subset.py, found {z.shape}")
    return 118 + (np.arange(z.shape[1]) + 0.5) / 240, -2 + (np.arange(z.shape[0]) + 0.5) / 240, z


def writecsv(path, rows):
    rows = list(rows)
    with Path(path).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def distance(x, y, lon, lat):
    l = np.deg2rad
    a = np.sin(l(y - lat) / 2) ** 2 + np.cos(l(y)) * np.cos(l(lat)) * np.sin(l(x - lon) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def interp(grid, x, y):
    ax, ay, z = grid
    a, b = np.broadcast_arrays(x, y)
    return RegularGridInterpolator((ay, ax), z, bounds_error=False, fill_value=np.nan)((b, a))


def snap(grid, mask, lon, lat, depth_band=None):
    """Nearest cell of the mask (optionally within a depth band) to a point: row, column, distance in km."""
    x, y, h = grid
    ix = int(np.argmin(abs(x - lon)))
    iy = int(np.argmin(abs(y - lat)))
    k = max(10, int(0.22 / min(x[1] - x[0], y[1] - y[0])))
    i = slice(max(0, ix - k), min(len(x), ix + k + 1))
    j = slice(max(0, iy - k), min(len(y), iy + k + 1))
    d = distance(x[None, i], y[j, None], lon, lat)
    ok = mask[j, i].copy()
    if depth_band:
        ok &= (h[j, i] >= depth_band[0]) & (h[j, i] <= depth_band[1])
    d[~ok] = np.inf
    if not np.isfinite(d).any():
        raise ValueError((lon, lat, depth_band))
    jj, ii = np.unravel_index(d.argmin(), d.shape)
    return j.start + jj, i.start + ii, round(d[jj, ii] / 1000, 4)


def output_folder(path):
    folder = Path(path)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


ROOT = Path(__file__).resolve().parents[1]
TAB = Path(os.environ.get("BASIN_WORK", ROOT / "work"))
BASE = ROOT.parent / "model/grids"
GEBCO = ROOT / "data/gebco_15s.npy"


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def port():
    """GEBCO pixel centres and the Talengen travel times in seconds, south to north."""
    path = ROOT.parent / "model-free/results/talengen.npz"
    with np.load(path) as data:
        return data["lon"], data["lat"], data["seconds"]


def pixel_index(coord, crop, origin):
    """Use the regional origin before indexing the crop, including at cell edges."""
    edge = origin + 0.5 / 240
    return np.rint((coord - edge) * 240).astype(int) - round((crop[0] - edge) * 240)
