# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Extract the western gauge and nearshore maxima from JAGURS SD02 and SD06."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file
from scipy.ndimage import maximum_filter

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def read_grid(path):
    with netcdf_file(path, mmap=False) as nc:
        v = nc.variables
        nx, ny = v["dimension"][:]
        x = np.linspace(*v["x_range"][:], nx)
        y = np.linspace(*v["y_range"][:], ny)
        z = v["z"]
        if z.node_offset != 0 or z.scale_factor != 1 or z.add_offset != 0:
            raise ValueError(f"Expected an unscaled gridline grid in {path}")
        field = z[:].astype(float).reshape(ny, nx)[::-1]
        if hasattr(z, "_FillValue"):
            field[field == z._FillValue] = np.nan
        return x, y, field


def coastal_mask(x, y, depth):
    """Approximate the 300 m strip by a square of neighbouring cells."""
    dx = 111195. * np.cos(np.radians(y.mean())) * (x[1] - x[0])
    width = max(1, int(np.rint(300. / dx)))
    return (depth > 0.) & maximum_filter(depth <= 0., size=2*width+1, mode="constant", cval=0)


def selectors(site, mesh):
    lon, lat = float(site["lon_deg"]), float(site["lat_deg"])
    grid = "SD06" if 123.95 < lon < 125.25 and 5.75 < lat < 6.65 else "SD02"
    x, y, depth, coast = mesh[grid]
    dx = (x - lon) * (111.195 * np.cos(np.radians(lat)))
    dy = (y - lat) * 111.195
    r = np.hypot(dx, dy[:, None])
    wet = depth > 0.
    gauge = (depth >= 2.) & (depth <= 30.)
    masks = {"wet": wet, "coast": coast, "gaugecell": gauge}
    ids = {(name, k): np.flatnonzero(mask & (r <= k)) for name, mask in masks.items()
           for k in (1, 2, 3) if k < 3 or name != "gaugecell"}
    return grid, r[wet].min(), ids


def extract(source, site, selection, depth, z):
    grid, nearest, ids = selection
    row = dict(source=source, site=site["site"], kind=site["kind"],
               observed_m=float(site["observed_m"]), grid=grid)
    for k in (1, 2, 3):
        wet = ids["wet", k]
        coast = ids["coast", k]
        row[f"wet_max_{k}km_m"] = np.nanmax(z[wet]) if wet.size else np.nan
        cell = coast[np.nanargmax(z[coast])] if coast.size else None
        row[f"coast_max_{k}km_m"] = z[cell] if cell is not None else np.nan
        row[f"coast_depth_{k}km_m"] = depth[cell] if cell is not None else np.nan
    for k in (1, 2):
        idx = ids["gaugecell", k]
        row[f"gaugecell_max_{k}km_m"] = np.nanmax(z[idx]) if idx.size else np.nan
        row[f"gaugecell_median_{k}km_m"] = np.nanmedian(z[idx]) if idx.size else np.nan
    row["nearest_wet_km"] = nearest
    return row


def compute(grids, runs):
    with (DATA / "sites.csv").open() as f:
        sites = list(csv.DictReader(f))
    with (DATA / "sources.csv").open() as f:
        sources = list(csv.DictReader(f))
    mesh = {}
    for grid in ("SD02", "SD06"):
        x, y, depth = read_grid(grids / f"bathy.{grid}.grd")
        mesh[grid] = x, y, depth, coastal_mask(x, y, depth)
    masks = [selectors(site, mesh) for site in sites]
    rows = []
    for source in sources:
        maxima = {}
        for grid, (x, y, _, _) in mesh.items():
            xx, yy, z = read_grid(runs / source["directory"] / f"{grid}.zmax.grd")
            np.testing.assert_allclose(xx, x, atol=2.e-5, rtol=0.)
            np.testing.assert_allclose(yy, y, atol=2.e-5, rtol=0.)
            maxima[grid] = z.ravel()
        for site, selected in zip(sites, masks, strict=True):
            grid = selected[0]
            rows.append(extract(source["source"], site, selected, mesh[grid][2].ravel(), maxima[grid]))
    return rows


def write(out, rows):
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: v if isinstance(v, str) else f"{v:.3f}" for k, v in row.items()})
    print(f"Wrote {len(rows)} source and site combinations.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grids", type=Path, default=HERE.parent / "model/grids")
    parser.add_argument("--runs", type=Path, default=DATA / "maxima")
    parser.add_argument("--out", type=Path, default=HERE / "results/nearfield_maxima.csv")
    args = parser.parse_args()
    write(args.out, compute(args.grids, args.runs))
