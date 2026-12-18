# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Recompute the JAGURS grids from the slip and depth tables of the joint models."""
import argparse
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from pyrocko.modelling import okada_ext
from scipy.interpolate import RectBivariateSpline
from scipy.io import netcdf_file

from displacement import ROOT, RUNS, BATHY, CASES, Grid, dtt_grid

JOINT = ("joint_two_faults", "double", "bend", "long", "long_north")


def degree_lengths(latitude):
    """Local WGS84 scale in metres per degree."""
    lat = np.deg2rad(latitude)
    e2 = 6.6943799901413165e-3
    w = np.sqrt(1 - e2 * np.sin(lat)**2)
    return (np.pi/180 * 6378137 * np.cos(lat)/w,
            np.pi/180 * 6378137 * (1-e2)/w**3)


def xy(lon, lat):
    dx, dy = degree_lengths(5.6)
    return (np.asarray(lon)-125.25)*dx, (np.asarray(lat)-5.6)*dy


def field(p, lon, lat):
    """Sum the contributions of the active rectangular subfaults, in east, north and up."""
    p = p[p.slip_m > 1.e-10]
    x, y = xy(p.lon, p.lat)
    a, b = p.length_km * 500, p.width_km * 500
    geo = np.column_stack([y, x, 1000*p.depth_km, p.strike, p.dip, -a, a, -b, b])
    rake = np.deg2rad(p.rake)
    slip = np.column_stack([np.cos(rake), np.sin(rake), np.zeros(len(p))])
    slip *= p.slip_m.to_numpy()[:, None]
    e, n = xy(lon, lat)
    receivers = np.column_stack([n, e, np.zeros_like(n)])
    values = okada_ext.okada(geo, slip, receivers, 33e9, 33e9, nthreads=1, stack_sources=1)
    return np.column_stack([values[:, 1], values[:, 0], -values[:, 2]])


def axis(bounds):
    """Fine spacing of 30 arcseconds near the rupture, coarser farther away."""
    intervals = zip(bounds, bounds[1:], [.10, .025, 1/120, .025, .10])
    parts = [np.linspace(a, b, int(np.ceil((b-a)/h)), endpoint=False) for a, b, h in intervals]
    return np.r_[*parts, bounds[-1]]


def splines(p, first):
    x = axis([120, 123.75, 124.2, 126.25, 127, 135] if first else
             [120, 123.8, 124.16, 126.29, 127, 135])
    y = axis([0, 3.8, 4.35, 6.65, 7.35, 15] if first else
             [0, 3.8, 4.11, 6.49, 7.12, 15])
    xx, yy = np.meshgrid(x, y)
    values = np.concatenate([field(p, a, b) for a, b in zip(np.array_split(xx.ravel(), 32),
                                                               np.array_split(yy.ravel(), 32))])
    funcs = [RectBivariateSpline(y, x, v.reshape(xx.shape)) for v in values.T]
    # Check against the direct solution at off-lattice receivers.
    rng = np.random.default_rng(8291 if first else 18103)
    if first:
        tx, ty = rng.uniform(124.2, 126.25, 800), rng.uniform(4.35, 6.65, 800)
    else:
        idx = rng.choice(len(p), min(120, len(p))*4, replace=True)
        tx = np.r_[rng.uniform(123.5, 127, 700), rng.uniform(124.2, 126., 1100),
                   p.lon.values[idx]+rng.normal(0, .04, len(idx))]
        ty = np.r_[rng.uniform(.8, 8, 700), rng.uniform(4.3, 6.2, 1100),
                   p.lat.values[idx]+rng.normal(0, .04, len(idx))]
    error = abs(field(p, tx, ty) - np.column_stack([f.ev(ty, tx) for f in funcs])).max()
    print(f"Maximum interpolation error on {len(tx)} receivers {1000 * error:.6g} mm", flush=True)
    if error > .001:
        raise ValueError("Interpolation error above one millimetre")
    return funcs


def save(grid, values, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    if grid.resolve() == out.resolve():
        raise ValueError("Select an output directory separate from the recorded inputs")
    # Preserve grid registration and source metadata. Replace every node and the range.
    shutil.copyfile(grid, out)
    with netcdf_file(out, "a", mmap=False) as nc:
        z = values[::-1].astype("f4").ravel()
        nc.variables["z"][:] = z
        nc.variables["z_range"][:] = [z.min(), z.max()]
    return np.max(np.abs(Grid.read(out).z - Grid.read(grid).z))


def recompute(name, out):
    first = name == "joint_two_faults"
    if name in CASES:
        source = RUNS / name
        raster = dtt_grid(name)
    else:
        source = ROOT / name if first else ROOT / "final" / name
        p = pd.read_csv(source / ("parameters.csv" if first else "slip.csv"))
        east, north, up = splines(p, first)
    errors = []
    for i in range(1, 7):
        g = Grid.read(BATHY / f"bathy.SD{i:02d}.grd")
        if name in CASES:
            grids = {"": raster.sample(g.y[:, None], g.x[None, :])}
        else:
            mx, my = degree_lengths(g.y)
            hy, hx = np.gradient(g.z, g.y, g.x, edge_order=2)
            ux, uy, uz = [f(g.y, g.x) for f in (east, north, up)]
            slope = ux*(hx/mx[:, None]) + uy*(hy/my[:, None])
            grids = {"": uz+slope} if first else {"vertical": uz, "combined": uz+slope}
        for term, data in grids.items():
            relative = Path(term) / "disp.multrupt" / f"disp.SD{i:02d}.000.grd"
            errors.append(save(source / relative, data, out / name / relative))
    largest = max(errors)
    print(f"{name}, {len(errors)} grids, largest difference from archived data {largest:.6g} m", flush=True)
    if largest > 2.e-6:
        raise ValueError(f"Unexpected displacement difference for {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*CASES, *JOINT))
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "grids")
    args = parser.parse_args()
    if args.out.resolve() in (ROOT.resolve(), RUNS.resolve(), (ROOT / "final").resolve()):
        parser.error("Use a separate output directory to preserve the recorded grids.")
    for name in ([args.case] if args.case else (*CASES, *JOINT)):
        recompute(name, args.out)
