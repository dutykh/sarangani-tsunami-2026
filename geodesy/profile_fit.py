# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Profile the dynamic gain with the same weights across restrictions and held-out folds."""

from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular, cho_solve, cho_factor
from scipy.optimize import nnls
from validation import (
    Problem,
    NAME,
    LAND,
    WEAK,
    INVERT,
    components,
    gram,
    combine,
    constrained,
    temporal,
    random_signs,
)
from land import quad
from mechanics import Cone, scan_gain, slip
from records import read, get, save, GREENS


class Estimate:
    def __init__(self, key):
        self.key = key
        self.sea = sea = key == "surface"
        self.tag = key
        if sea:
            import sea_inverse as si

            self.ids = ids = list(si.SOURCES.id)
            data = components(read("waves"), np.load(GREENS / "water.npz")["response"])
            b = read("water_settings").iloc[0]
            L, D, self.ij = si.penalty(ids)
            self.P = (b.alpha**2 * L.T @ L + b.beta**2 * D.T @ D) / len(ids)
            Z = {n: np.c_[q["X"], q["y"]] for n, q in data.items()}
            self.wt = {s: (b.dart if s == "DART" else 1.0) ** 2 for s in INVERT}
            static = np.zeros_like(Z[NAME][:, :-1])
        else:
            self.p = p = Problem(key)
            b = read("settings").set_index("model").loc[key]
            self.P = p.penalty(b.smooth)
            self.wt = p.weights(b.tsunami, b.regional)
            Z = p.Zs.copy()
            data = p.waves
            static = p.static
        self.b = b
        self.data = data
        self.Z = Z
        self.static = static
        self.dyn = Z[NAME][:, :-1] - static
        self.G = {n: gram(z) for n, z in Z.items() if n != NAME}
        self.rest = combine(self.G, self.wt)
        self.null = "no_ridge_up" if sea else "joint_north"
        self.main = "all" if sea else "joint"

    def station(self, g):
        return np.c_[self.static + g * self.dyn, self.Z[NAME][:, -1]]

    def solve(self, weights=None, restrict="", fixed=None, training=None, mask=None, cap=None):
        if self.sea:
            import sea_inverse as si
        wt = self.wt if weights is None else weights
        G = self.G if training is None else {s: u for s, u in training.items() if s != NAME}
        rest = combine(G, wt)
        if wt.get(NAME, 0.0) == 0 or (training is not None and NAME not in training):
            fixed = 1.0

        def value(g):
            Z = self.station(g)
            if mask is not None:
                Z = Z[mask]
            T = gram(Z)
            H = rest + wt.get(NAME, 0.0) * T
            if self.sea:
                if restrict:
                    x = si.nonpositive(
                        {**G, NAME: T},
                        self.P,
                        np.sqrt(wt["DART"]),
                        self.ids,
                        0.0001,
                        restrict == "no_ridge_up",
                    )
                else:
                    x = cho_solve(cho_factor(H[:-1, :-1] + self.P), H[:-1, -1])
            elif cap:
                k = self.p.keep if restrict else np.ones(len(self.P), bool)
                x = constrained(H, self.P, k if restrict else None)
                if self.p.info["local"] @ slip(x) > cap:
                    mass = self.p.info["local"][k[: self.p.n]]
                    x[k] = Cone(mass, cap).solve(
                        (H[:-1, :-1] + self.P)[np.ix_(k, k)], H[:-1, -1][k]
                    )
            else:
                x = constrained(H, self.P, self.p.keep if restrict else None)
            return quad(x, H) + x @ self.P @ x, x

        g = scan_gain(value)[0] if fixed is None else fixed
        score, x = value(g)
        return float(g), x, score

    def simulate(self, solution, truth, count, seed):
        gain, x, _ = solution
        ng, x0, _ = truth
        rng = np.random.default_rng(seed)
        if self.sea:
            Z = {**self.Z, NAME: self.station(gain)}
            residual = {
                n: (z[:, -1] - z[:, :-1] @ x)[:, None] * random_signs(self.data[n]["t"], count, rng)
                for n, z in Z.items()
            }
        else:
            self.p.store(NAME, self.station(gain))
            residual = self.p.resample(x, count, rng)
        gen = {**self.Z, NAME: self.station(ng)}
        obs = {n: (z[:, :-1] @ x0)[:, None] + residual[n] for n, z in gen.items()}
        Y, gains = repeat_fit(
            self.sea, self.Z, self.wt, obs, self.P, self.rest, self.static, self.dyn
        )

        return Y, gains


def repeat_fit(sea, Z, wt, obs, P, rest, static, dyn):
    # Combine only the normal matrices and right-hand sides. The common constant in
    # the objective is independent of the gain, and drops out of the comparison.
    k = obs[NAME].shape[1]
    q = Z[NAME]
    V = rest[:-1, :-1] + P
    rhs = sum(wt[n] * z[:, :-1].T @ obs[n] / len(z) for n, z in Z.items() if n != NAME)
    scale = wt[NAME] / len(q)
    Q0 = V + scale * static.T @ static
    cross = scale * static.T @ dyn
    Q1 = cross + cross.T
    Q2 = scale * dyn.T @ dyn
    F0 = rhs + scale * static.T @ obs[NAME]
    F1 = scale * dyn.T @ obs[NAME]

    @lru_cache(maxsize=96)
    def chol(g):
        return cholesky(Q0 + g * Q1 + g**2 * Q2, lower=False)

    def fit_one(g, draw):
        R = chol(g)
        t = F0[:, draw] + g * F1[:, draw]
        if sea:
            y = cho_solve((R, False), t)
        else:
            y = nnls(R, solve_triangular(R.T, t, lower=True), maxiter=10 * len(t))[0]
        return -y @ t, y

    fits = []
    gains = []
    for j in range(k):
        a, _ = scan_gain(lambda g: fit_one(g, j))
        f, z = fit_one(a, j)
        assert f <= fit_one(1.0, j)[0] + 1e-8
        if j in (0, 37, 99):
            hz = combine(
                {
                    n: gram(np.c_[u[:, :-1] if n != NAME else static + a * dyn, obs[n][:, j]])
                    for n, u in Z.items()
                },
                wt,
            )
            test = (
                cho_solve(cho_factor(hz[:-1, :-1] + P), hz[:-1, -1]) if sea else constrained(hz, P)
            )
            assert np.max(abs(z - test)) < 1.0e-6
        fits.append(z)
        gains.append(a)
    draws = np.array(fits).T
    chol.cache_clear()
    return draws, gains


def held(e):
    if e.sea:
        import sea_inverse as si

        splits = si.schedule(e.data)[1][:4]
    else:
        splits = list(zip(e.p.train, e.p.test))
    rows = []
    # Guarded time segments are common to all six stations. Estimate the gain on training
    # data only, including in the constrained solution, before predicting the held segment.
    for i, (tr, te) in enumerate(splits):
        a, t = temporal(e.data[NAME]["t"], i)
        for label in [e.main, e.null] + (["no_south_up"] if e.sea else []):
            gain, x, f = e.solve(training=tr, mask=a, restrict="" if label == e.main else label)
            for s, B in te.items():
                val = gram(e.station(gain)[t]) if s == NAME else B
                rows.append(
                    dict(
                        model=label,
                        fold=i,
                        gain=gain,
                        station=s,
                        mse=quad(x, val),
                        zero=val[-1, -1],
                    )
                )
    df = pd.DataFrame(rows)
    save(e.tag + "_folds", df)
    out = []
    for model, u in df.groupby("model", sort=False):
        score = u.groupby("station")[["mse", "zero"]].sum()
        rel = (score.mse / score.zero).to_dict()
        out.append(
            dict(
                model=model,
                sea_cv=np.mean([rel[k] for k in INVERT]),
                mean_standardised=u[u.station.isin(INVERT)].mse.mean(),
                land_cv=np.nan
                if e.sea
                else (sum(rel[k] for k in LAND[:3]) + rel["coast"] * WEAK) / (3 + WEAK),
                reg_cv=rel.get("regional", np.nan),
                **rel,
            )
        )
    save(e.tag + "_held", out)
    print(e.tag, pd.DataFrame(out).round(4).to_string(index=False), flush=True)

    scores = pd.DataFrame(out)
    ref = get(e.tag + "_held")
    print("Maximum held-out score change", abs(scores.sea_cv - ref.sea_cv).max())
    np.testing.assert_allclose(scores.sea_cv, ref.sea_cv, atol=2.0e-6)
    np.testing.assert_allclose(scores[list(INVERT)], ref[list(INVERT)], atol=1e-5)
    return scores
