# Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""The direct Gaussian sources and two-grid JAGURS inputs."""

import csv
import math
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RUNS = HERE / "runs"
DEPTH = {"SD01": HERE.parent / "model/grids/bathy.SD01.grd",
         "SD02": DATA / "bathy.SD02.grd"}
NAMES = {1: "Talengen", 2: "Davao", 3: "Bitung", 4: "Kema", 5: "DART",
         6: "Malakal", 11: "Kiamba", 12: "Kalamansig", 13: "Maasim"}
MINUTE = np.arange(150) + 0.3
SNAP = np.arange(30., 9001., 30.)


def read_rows(filename):
    with (DATA / filename).open(newline="") as f:
        return list(csv.DictReader(f))


UNITS = read_rows("units.csv")
GAUGES = read_rows("gauges.csv")


def query(station):
    """Time in seconds at the instrument, allowing for the DART delay."""
    return (MINUTE - (0.94692 if station == "DART" else 0.)) * 60.


def read_grid(path):
    """Read a gridline-registered GMT grid in order of increasing latitude."""
    with netcdf_file(path, mmap=False) as f:
        v = f.variables
        nx, ny = map(int, v["dimension"][:])
        x = np.linspace(*v["x_range"][:], nx)
        y = np.linspace(*v["y_range"][:], ny)
        z = v["z"]
        if z.node_offset != 0:
            raise ValueError(f"Expected gridline registration in {path}")
        a = z[:].astype(float).reshape(ny, nx)[::-1]
        if z.scale_factor != 1. or z.add_offset != 0.:
            a = a * float(z.scale_factor) + float(z.add_offset)
        return x, y, a


def write_grid(path, x, y, z, title):
    """Write a GMT netCDF grid in north-to-south order."""
    z = np.asarray(z, dtype=np.float32)
    with netcdf_file(path, "w", version=1) as nc:
        nc.title = title
        nc.source = "sarangani2026 18_unit_sources.py"
        nc.createDimension("side", 2)
        nc.createDimension("xysize", z.size)
        for key, values in (("x_range", [x[0], x[-1]]), ("y_range", [y[0], y[-1]]),
                            ("z_range", [z.min(), z.max()]),
                            ("spacing", [x[1] - x[0], y[1] - y[0]])):
            nc.createVariable(key, "d", ("side",))[:] = values
        nc.createVariable("dimension", "i", ("side",))[:] = [len(x), len(y)]
        var = nc.createVariable("z", "f", ("xysize",))
        var.scale_factor = 1.0
        var.add_offset = 0.0
        var.node_offset = np.int32(0)
        var[:] = z[::-1].ravel()


def gaussian(x, y, row):
    """One metre at the centre, with a local plane tangent at that latitude."""
    lon, lat = float(row["lon"]), float(row["lat"])
    ix = (x > lon - 2.5) & (x < lon + 2.5)
    iy = (y > lat - 2.5) & (y < lat + 2.5)
    east = (x[ix] - lon) * (111.195 * math.cos(math.radians(lat)))
    north = (y[iy] - lat) * 111.195
    z = np.zeros((len(y), len(x)))
    z[np.ix_(iy, ix)] = np.exp(-(east**2 + north[:, None]**2) / float(row["radius_km"])**2)
    return z


def prepare(folder, source, reciprocal=False):
    """Create a case for either a direct source or a receiver impulse."""
    (folder / "disp").mkdir(parents=True, exist_ok=True)
    lines = []
    for name, path in DEPTH.items():
        x, y, h = read_grid(path)
        link = folder / path.name
        if link.exists() or link.is_symlink():
            if not link.samefile(path):
                raise FileExistsError(f"Different bathymetry at {link}")
        else:
            link.symlink_to(path.resolve().relative_to(folder.resolve(), walk_up=True))
        if reciprocal:
            from contract import impulse
            z = impulse(name, x, y, h, source)
            title = f"receiver {source['station']} {name}"
        else:
            z = gaussian(x, y, source)
            title = f"unit source {source['id']} {name}"
        disp = f"disp/disp.{name}.grd"
        write_grid(folder / disp, x, y, z, title)
        (folder / f"disp.{name}.list").write_text(f"./{disp}\n")
        lines.append(f"{name} SD01 1 {path.name} disp.{name}.list\n")
    (folder / "gridfile.dat").write_text("".join(lines))
    gauges = [f"{float(g['lat']):.6f} {float(g['lon']):.6f} {g['id']} #{g['name']}\n" for g in GAUGES]
    (folder / "gauges.txt").write_text(f"{len(gauges)}\n" + "".join(gauges))
    params = "&params" + (DATA / "tsun.par").read_text().split("&params", 1)[1]
    if reciprocal:
        params = params.replace("itmap=18010", "itmap=60")
    (folder / "tsun.par").write_text(params)
