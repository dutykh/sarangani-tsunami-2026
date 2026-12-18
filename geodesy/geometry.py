# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Form new rectangular half-space responses from a mesh table and the SD02 bathymetry."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from pyrocko.modelling import okada_ext
from invert import invert
from records import DATA, read, write, load_csv
from wet_mask import grd
from elastic import degree_lengths
from mechanics import xy, moments
from sea_grid import bumps


class GaussianProjection:
    def __init__(self, path):
        # Original unit grid in the classic GMT format. Convert the file to increasing latitude.
        x, y, h = grd(path)
        self.x, self.y = x, y
        if h.shape != (1729, 841) or not np.allclose(
            [x[0], y[0], x[-1], y[-1]], [123.5, 0.8, 127.0, 8.0]
        ):
            raise ValueError("Expected the 15 arcsecond unit SD02 grid.")
        q = np.deg2rad(y)
        mx, my = degree_lengths(y)
        dy, dx = np.gradient(h, y, x, edge_order=2)
        self.hx = dx / mx[:, None]
        self.hy = dy / my[:, None]
        area = self.area = (h > 0) * np.cos(q)[:, None]
        g = read("gaussians")
        u, v = bumps(x, y)
        B = np.empty((len(g), len(g)))
        self.footprints = []
        for k in range(len(g)):
            i, j = [np.flatnonzero(a > 1e-15) for a in (u[k], v[k])]
            r = slice(j[0], j[-1] + 1)
            c = slice(i[0], i[-1] + 1)
            window = np.outer(v[k, r], u[k, c]) * area[r, c]
            self.footprints.append((r, c, v[k, r], u[k, c]))
            B[k] = np.einsum("ji,ki,kj->k", window, u[:, c], v[:, r], optimize=True)
        self.factor = cho_factor((B + B.T) / 2)

    def coefficients(self, eta):
        # The data arrays must be indexed from south to north and west to east.
        if eta.shape != self.area.shape:
            raise ValueError("Expected a full SD02 field.")
        z = self.area * eta
        b = np.array([v @ (z[r, c] @ u) for r, c, v, u in self.footprints])
        coef = cho_solve(self.factor, b)
        power = np.sum(z * eta)
        relative_error = np.sqrt(max(0.0, power - coef @ b) / max(power, 1.0e-30))
        return coef, relative_error

    def bed(self, patch):
        v = np.empty_like(self.area)
        for i in range(0, len(self.y), 48):
            j = slice(i, i + 48)
            x, y = np.meshgrid(self.x, self.y[j])
            disp = elastic(patch, x.ravel(), y.ravel())[:, :, 0].reshape(*x.shape, 3)
            v[j] = disp[:, :, 2] + disp[:, :, 0] * self.hx[j] + disp[:, :, 1] * self.hy[j]
        return self.coefficients(v)


def elastic(p, x, y):
    e, n = xy(x, y)
    s, t = xy(p.lon, p.lat)
    a = 500 * p.length_km
    b = 500 * p.width_km
    geom = np.c_[1000 * t, 1000 * s, p.depth_km * 1000, p.strike, p.dip, -a, a, -b, b].astype(float)
    direction = np.c_[np.cos(np.deg2rad(p.rake)), np.sin(np.deg2rad(p.rake)), np.zeros(len(p))]
    pts = np.c_[1000 * n, 1000 * e, np.zeros(len(e))]
    u = okada_ext.okada(geom, direction, pts, 33.0e9, 33.0e9, nthreads=1, stack_sources=0)
    z = u.transpose(1, 2, 0)[:, [1, 0, 2]].copy()
    z[:, 2] *= -1
    return z


def static_displacements(q):
    """Column order follows the end-member rakes of the input patches."""
    radar, gnss, coast, sites = [read(s) for s in ["radar", "gnss", "coast", "unit_points"]]
    allpts = pd.concat([a[["lon", "lat"]] for a in [radar, gnss, coast, sites.iloc[:6]]])
    u = elastic(q, allpts.lon, allpts.lat)
    directions = np.vstack(
        [radar[["e", "n", "u"]], np.eye(3)[["ENU".index(c) for c in gnss.component]]]
    )
    m = len(directions)
    return dict(
        land=np.einsum("ij,ijk->ik", directions, u[:m]),
        coast=u[m : m + len(coast), 2],
        site_up=u[-6:, 2],
    )


def build(template, mesh, directory, bathy=None):
    if template not in ("pair", "double", "bend"):
        raise ValueError("New geometries require a half-space model without regional data.")
    if directory.resolve() == DATA.resolve():
        raise ValueError("Save new models separately.")
    directory.mkdir(exist_ok=True, parents=True)
    p = load_csv(mesh)
    if p.duplicated(["sheet", "i", "j"]).any():
        raise ValueError("Repeated patch index in a sheet.")
    p["area_km2"] = p.length_km * p.width_km
    info = moments(p, read("rigidity"))
    p["M_per_m"] = info["local"]
    p["M500_per_m"] = info["local_500"]
    write(directory / (template + "_mesh.csv"), p)
    q = pd.concat([p.assign(rake=p.rake + r) for r in [-30, 30]], ignore_index=True)
    operators = static_displacements(q)
    if template == "pair":
        operators = {"land": operators["land"]}
    if template != "pair":
        if bathy is None:
            raise ValueError("Supply the original unit bathy.SD02.grd for tsunami calculations.")
        grid = GaussianProjection(bathy)
        P = [grid.bed(q.iloc[[k]]) for k in range(len(q))]
        operators["projection"] = np.column_stack([z for z, r in P])
        write(directory / "projection.csv", q.assign(relative_rms=[r for z, r in P]))
    np.savez_compressed(directory / (template + ".npz"), **operators)
    for key, val in invert(template, directory=directory).items():
        write(directory / (key + ".csv"), val)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("template", choices=["pair", "double", "bend"])
    a.add_argument("mesh", type=Path)
    a.add_argument("directory", type=Path)
    a.add_argument("--bathy", type=Path)
    build(**vars(a.parse_args()))
