# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Local WGS84 position, local rigidity, rake components and penalised slip inversion."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy import sparse
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls
import clarabel as cl

CAP = 6.12
ref_lon, ref_lat = 125.25, 5.6
e2 = 6.6943799901413165e-3
r = np.pi / 180 * 6378.137
w = np.sqrt(1 - e2 * np.sin(np.deg2rad(ref_lat)) ** 2)
dx, dy = r * np.cos(np.deg2rad(ref_lat)) / w, r * (1 - e2) / w**3


def xy(lon, lat):
    return (np.asarray(lon) - ref_lon) * dx, (np.asarray(lat) - ref_lat) * dy


def ll(x, y):
    return ref_lon + x / dx, ref_lat + y / dy


def points(p):
    return np.column_stack(xy(p.lon, p.lat))


def design(lon, lat):
    return np.column_stack((np.ones(len(lon)), np.asarray(lon) - 125.25, np.asarray(lat) - 6))


def directions(strike, dip):
    s, d = np.deg2rad([strike, dip])
    return np.array([np.sin(s), np.cos(s), 0]), np.array(
        [np.cos(s) * np.cos(d), -np.sin(s) * np.cos(d), -np.sin(d)]
    )


def regular(p):
    n = len(p)
    L = np.zeros((n, n))
    keys = {(q.sheet, q.i, q.j): idx for idx, q in enumerate(p.itertuples())}
    for a, r0 in enumerate(p.itertuples()):
        for di, dj, length in [(1, 0, r0.length_km), (0, 1, r0.width_km)]:
            b = keys.get((r0.sheet, r0.i + di, r0.j + dj))
            if b is None:
                continue
            if not np.isfinite(length):
                length = np.linalg.norm(
                    np.r_[
                        xy(r0.lon - p.lon.iloc[b] + ref_lon, r0.lat - p.lat.iloc[b] + ref_lat),
                        r0.depth_km - p.depth_km.iloc[b],
                    ]
                )
            L[a, b] = L[b, a] = (15 / length) ** 2
    L -= np.diag(L.sum(axis=1))
    # Laplacian of vector slip. Inner product of endpoint vectors is cos(60 degrees).
    assert np.max(abs(L.sum(axis=1))) < 1e-10
    B = np.array([[1.0, 0.5], [0.5, 1.0]])
    return np.kron(B, L.T @ L), np.kron(B, np.eye(n)) / 20**2


def slip(x):
    a, b = np.split(x, 2)
    return np.hypot(np.cos(np.pi / 6) * (a + b), 0.5 * (b - a))


def fitted(p, x):
    a, b = np.split(x, 2)
    return p.assign(
        rake0=p.rake,
        rake=p.rake + np.rad2deg(np.arctan2(0.5 * (b - a), np.cos(np.pi / 6) * (a + b))),
        minus_m=a,
        plus_m=b,
        slip_m=slip(x),
    )


def solve(Q, f):
    R = cholesky((Q + Q.T) / 2, lower=False, check_finite=False)
    y = solve_triangular(R.T, f, lower=True, check_finite=False)
    return nnls(R, y, maxiter=len(y) * 10)[0]


class Cone:
    """Squared error on a nonnegative two-rake basis with exact sum of patch moment norms capped."""

    def __init__(self, weights, cap=CAP):
        self.w = np.asarray(weights)
        self.cap = cap
        n = self.n = len(self.w)
        I = sparse.eye(n, format="csc")
        Z = 0 * I
        # Variables [minus,plus,absolute]. Last cone slack [t,cos30*(minus+plus),.5*(plus-minus)].
        G = sparse.bmat(
            [
                [Z, Z, -I],
                [-0.8660254037844386 * I, -0.8660254037844386 * I, Z],
                [0.5 * I, -0.5 * I, Z],
            ],
            format="csc",
        )
        G = G[np.arange(3 * n).reshape(3, n).T.ravel()]
        self.B = sparse.vstack(
            [-sparse.eye(2 * n, 3 * n), np.r_[np.zeros(2 * n), self.w][None, :], G], format="csc"
        )
        self.b = np.r_[np.zeros(2 * n), cap, np.zeros(3 * n)]
        self.cones = [cl.NonnegativeConeT(2 * n + 1)] + [cl.SecondOrderConeT(3) for _ in range(n)]
        s = self.settings = cl.DefaultSettings()
        s.verbose = False
        s.max_threads = 1
        s.tol_gap_abs = 1e-7
        s.tol_gap_rel = 1e-8
        s.tol_feas = 1e-8

    def solve(self, Q, f, extra=None):
        n = self.n
        H = sparse.block_diag(
            [sparse.csc_matrix(np.triu(Q)), sparse.csc_matrix((n, n))], format="csc"
        )
        B, b, cones = self.B, self.b, self.cones
        if extra is not None:
            E, h = extra
            B = sparse.vstack([B, sparse.hstack([E, sparse.csc_matrix((len(h), n))])], format="csc")
            b = np.r_[b, h]
            cones = cones + [cl.NonnegativeConeT(len(h))]
        result = cl.DefaultSolver(H, np.r_[-f, np.zeros(n)], B, b, cones, self.settings).solve()
        if str(result.status) not in ("Solved", "AlmostSolved"):
            raise ValueError(result.status)
        x = np.maximum(0.0, np.array(result.x[: 2 * n]))
        assert self.w @ slip(x) < self.cap + 5e-5
        return x

    def fit(self, B, M):
        return self.solve(B[:-1, :-1] + M, B[:-1, -1])


def moments(p, prof, slabmesh=None):
    # Clip every fault element in 3-D at the layer boundaries. Return moments per metre.
    # Integrating over along-strike t in [-.5,.5] turns the latitude cut into a linear function of down dip.
    area = p.area_km2.to_numpy() * 1e-5
    z = p.depth_km.to_numpy()

    def mu(h):
        return prof.GPa.values[np.searchsorted(prof.bottom_km, h, side="right")]

    if slabmesh is not None:
        # Exact area of each planar triangle in each depth/latitude strip via polygon clipping.
        tri = np.asarray(slabmesh.triangles) / 1000
        groups = np.array(slabmesh.groups)

        def wt(t):
            return np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) / 2

        def cut(v, k, lim, sign):
            out = []
            for a, b in zip(v, v[1:] + v[:1]):
                ia = (a[k] - lim) * sign <= 0
                if ia:
                    out.append(a)
                if ia != ((b[k] - lim) * sign <= 0):
                    out.append(a + (b - a) * (lim - a[k]) / (b[k] - a[k]))
            return out

        def mass(layers, lat):
            v = np.zeros(len(p))
            for group, t in zip(groups, tri):
                pol = cut(list(t), 1, (lat - ref_lat) * dy, 1)
                for lo, hi, g in layers:
                    h = cut(cut(pol, 2, -hi, -1), 2, -lo, 1)
                    for j in range(2, len(h)):
                        v[group] += g * wt([h[0], h[j - 1], h[j]]) * 1e-5
            return v

        info = {}
        for kind, ls in [
            ("33", [(0, 500, 33)]),
            ("KK", [(0, 24, 40), (24, 500, 72)]),
            ("local", prof[["top_km", "bottom_km", "GPa"]].values),
        ]:
            for tag, lim in [("", 10), ("_556", 5.56), ("_500", 5.0)]:
                info[kind + tag] = mass(ls, lim)
        assert np.allclose(info["33"], area * 33)
    else:
        strike, dip = np.deg2rad(p.strike), np.deg2rad(p.dip)
        zspan = (p.width_km * np.sin(dip)).values
        aa = abs(p.length_km * np.cos(strike)).to_numpy()
        bb = (-p.width_km * np.cos(dip) * np.sin(strike)).to_numpy()
        assert (z - zspan / 2 >= 0).all()

        def part(lo, hi, lat):
            l = np.clip((lo - z) / zspan, -0.5, 0.5)
            h = np.clip((hi - z) / zspan, -0.5, 0.5)
            # Midpoint rule is exact once split at either edge of the latitude transition.
            y = (lat - p.lat.to_numpy()) * dy
            b = np.where(abs(bb) < 1e-10, 1.0, bb)
            v1, v2 = [
                np.where(abs(bb) < 1e-10, h, np.clip((y + s * aa / 2) / b, l, h)) for s in (-1, 1)
            ]
            t = np.sort([l, h, v1, v2], axis=0)
            f = np.clip(0.5 + (y - bb * (t[:-1] + t[1:]) / 2) / np.maximum(aa, 1e-12), 0, 1)
            return np.sum(f * np.diff(t, axis=0), axis=0)

        info = {}
        for kind, ls in [
            ("33", [(0, 500, 33)]),
            ("KK", [(0, 24, 40), (24, 500, 72)]),
            ("local", prof[["top_km", "bottom_km", "GPa"]].values),
        ]:
            for tag, lim in [("", 10), ("_556", 5.56), ("_500", 5.0)]:
                info[kind + tag] = area * sum(g * part(lo, hi, lim) for lo, hi, g in ls)
        assert np.allclose(info["33"], area * 33)
    info["KKcen"] = area * np.where(z < 24, 40, 72)
    info["localcen"] = area * mu(z)
    return info


def scan_gain(fn):
    # Profile the gain jointly with every slip or surface coefficient. Include zero and unity explicitly.
    grid = np.unique(np.r_[0.0, 1.0, np.geomspace(0.0625, 32, 25)])
    ids = [fn(t)[0] for t in grid]
    idx = np.argmin(ids)
    opts = [(ids[idx], grid[idx])]
    for j in range(1, len(grid) - 1):
        if ids[j] <= min(ids[j - 1], ids[j + 1]):
            trial = minimize_scalar(
                lambda t: fn(t)[0],
                bounds=(grid[j - 1], grid[j + 1]),
                method="bounded",
                options={"xatol": 0.0005},
            )
            opts.append((trial.fun, trial.x))
    return min(opts)[1], pd.DataFrame(dict(gain=grid, objective=ids))
