# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Moment and vertical displacement under a fixed increase in the penalised misfit."""

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy import sparse
import clarabel as cl
from mechanics import CAP, slip, Cone, fitted
from land import Obs, project_precision
from search import model
from records import get, save as write
from scipy.optimize import brentq


class Region:
    """Intersect the exact moment constraint with a sublevel set of the profiled quadratic."""

    def __init__(self, obs, G, M, weights, delta, cap=CAP):
        P = project_precision(obs)
        c = self.c = Cone(weights, cap)
        self.n = n = c.n
        B = obs.project(G)
        Q = B.T @ P @ B + M
        f = B.T @ P @ obs.d
        self.x = x = c.solve(Q, f)
        R = self.R = cholesky((Q + Q.T) / 2)
        self.y = y = solve_triangular(R.T, f, lower=True)
        self.J0 = self.loss(x)
        r = np.sqrt(self.J0 + delta)
        self.A = sparse.vstack(
            [
                c.B,
                sparse.hstack([np.vstack([np.zeros(2 * n), R]), sparse.csc_matrix((1 + 2 * n, n))]),
            ],
            format="csc",
        )
        self.b = np.r_[c.b, r, y]
        self.cones = c.cones + [cl.SecondOrderConeT(1 + 2 * n)]
        self.H = sparse.csc_matrix((3 * n, 3 * n))
        self.limit = delta
        self.settings = c.settings

    def loss(self, x):
        v = self.R @ x - self.y
        return v @ v

    def minimize(self, linear, weights=None):
        n = self.n
        f = np.r_[linear, np.zeros(n) if weights is None else weights]
        f /= max(abs(f))
        sol = cl.DefaultSolver(self.H, f, self.A, self.b, self.cones, self.settings).solve()
        if str(sol.status) not in ("Solved", "AlmostSolved"):
            raise RuntimeError(sol.status)
        x = np.maximum(np.asarray(sol.x)[: 2 * n], 0)
        assert self.loss(x) - self.J0 < self.limit + 0.01 and self.c.w @ slip(x) < self.c.cap + 1e-4
        return x


def srange(reg, w):
    # Minimum is convex. A linear sum bounds the maximum from above.
    # A sequence of supporting directions supplies feasible lower witnesses for that maximum.
    n = len(w)
    lo = reg.minimize(np.zeros(2 * n), w)
    direction = np.tile(w, 2)
    hi = reg.minimize(-direction)
    upper = min(direction @ hi, reg.c.cap)
    for _ in range(6):
        u, v = np.split(hi, 2)
        den = slip(hi)
        d0 = (u + 0.5 * v) / np.maximum(den, 1e-10)
        d1 = (v + 0.5 * u) / np.maximum(den, 1e-10)
        d0[den < 1e-6] = d1[den < 1e-6] = np.sqrt(0.75)
        nxt = reg.minimize(-np.r_[w * d0, w * d1])
        diff = w @ (slip(nxt) - den)
        if diff > 0:
            hi = nxt
        if diff < 1e-5:
            break
    return lo, hi, upper


def main():
    obs = Obs()
    out = []
    sites = []
    paths = []
    allx = []
    overall = []
    for name in ["pair", "layered", "west", "east"]:
        p, G, x, M, info = model(name, obs)
        cases = [(13.0, CAP)]
        if name in ("pair", "layered"):
            cases += [(4.0, CAP), (13.0, 7.5)]
        for delta, cap in cases:
            reg = Region(obs, G, M, info["local"], delta, cap)
            if cap == CAP:
                assert np.max(abs(x - reg.x)) < 0.005
            il = info["local"]
            xmin = reg.minimize(np.zeros(len(x)), il)
            overall.append(
                dict(
                    model=name, delta=delta, cap=cap, best=il @ slip(reg.x), minimum=il @ slip(xmin)
                )
            )
            for key in ["556", "500"]:
                w = info["local_" + key]
                low, high, upper = srange(reg, w)
                out.append(
                    dict(
                        model=name,
                        delta=delta,
                        cap=cap,
                        cut=key,
                        best=w @ slip(reg.x),
                        minimum=w @ slip(low),
                        feasible_max=w @ slip(high),
                        outer_max=upper,
                        total_min_case=il @ slip(low),
                        total_max_case=il @ slip(high),
                        cost_min=reg.loss(low) - reg.J0,
                        cost_max=reg.loss(high) - reg.J0,
                    )
                )
                if delta == 13 and cap == CAP:
                    print(name, key, out[-1]["minimum"], out[-1]["feasible_max"], upper)
                if name in ("pair", "layered") and key == "500" and cap == CAP:
                    for amount in [0, 0.2, 0.5, 0.718, 0.78336, 1.0, 1.5, 2.0]:
                        a0, a1 = w @ slip(low), w @ slip(high)
                        if amount < a0 - 1e-5 or amount > a1:
                            continue
                        t = (
                            0
                            if amount <= a0
                            else brentq(lambda t: w @ slip((1 - t) * low + t * high) - amount, 0, 1)
                        )
                        u = (1 - t) * low + t * high
                        score = obs.evaluate(name, G @ u)[0]
                        paths.append(
                            dict(
                                model=name,
                                delta=delta,
                                requested=amount,
                                achieved=w @ slip(u),
                                total=il @ slip(u),
                                cost=reg.loss(u) - reg.J0,
                                chi=score["chi2"],
                                GNSS_mm=score["GNSS_wrms_mm"],
                                sb6_mm=score["sb6_wrms_mm"],
                                sb7_mm=score["sb7_wrms_mm"],
                            )
                        )
                        if delta == 13 and amount in (0, 0.718, 0.78336):
                            allx.append(fitted(p, u).assign(model=name, target=amount))
            if delta != 13 or cap != CAP:
                continue
            for i, row in obs.c.iterrows():
                if name in ("east", "west") and row.kind == "GEER":
                    continue
                a = G[i + obs.n, 2]
                v1 = reg.minimize(a)
                v2 = reg.minimize(-a)
                sites.append(
                    dict(
                        model=name,
                        idx=i,
                        site=row.site,
                        kind=row.kind,
                        reported=row.reported_m,
                        fit=a @ x,
                        min_U=a @ v1,
                        max_U=a @ v2,
                        required_tide_fit=a @ x - row.reported_m,
                        tide_lo=a @ v1 - row.reported_m,
                        tide_hi=a @ v2 - row.reported_m,
                    )
                )
            if allx:
                write("southern_witnesses", pd.concat(allx))
            write("uplift_bounds", sites)
        write("moment_bounds", out)
        write("total_bounds", overall)
        write("southern_trade", paths)
    cols = ["minimum", "feasible_max", "outer_max"]
    np.testing.assert_allclose(pd.DataFrame(out)[cols], get("moment_bounds")[cols], atol=0.001)
    np.testing.assert_allclose(
        pd.DataFrame(sites)[["min_U", "max_U"]],
        get("uplift_bounds")[["min_U", "max_U"]],
        atol=0.0001,
    )


if __name__ == "__main__":
    main()
