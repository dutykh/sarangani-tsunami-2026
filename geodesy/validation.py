# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Joint land and tsunami data groups, predictive scores and residual simulations."""

from itertools import product
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls
from land import Obs, CV, quad
from mechanics import regular, points, solve
from records import get, read, save, GREENS, RESULTS
from invert import TG as INVERT, wave_design
from regional import stf

LAND = ("sb6", "sb7", "GNSS", "coast")
WEAK = 0.20
NAME = "Talengen"
LAM2 = (0.003125, 0.0125, 0.05, 0.2, 0.8, 3.2)
WG = (0.25, 1.0, 4.0, 16.0)
RG = (0.5, 2.0, 8.0, 32.0, 128.0)
SPEEDS = (2.0, 2.5, 3.0, 3.5)
TYPES = ("double", "bend", "long")


def temporal(t, fold):
    # Hold out contiguous eight-minute pieces and discard the three nearest minutes in training.
    block = np.floor((t - t.min()) / 8).astype(int)
    sel = block % 4 == fold
    keep = np.ones(len(t), dtype=bool)
    if sel.any():
        keep = np.min(abs(t[:, None] - t[sel]), axis=1) > 3.001
    return keep, sel


def random_signs(t, k, rng, width=8.0):
    signs = np.empty((len(t), k))
    for j in range(k):
        a = np.floor((t + rng.uniform(0, width)) / width).astype(int)
        signs[:, j] = rng.choice([-1.0, 1.0], size=a.max() + 1)[a]
    return signs


def gram(z):
    return z.T @ z / max(len(z), 1)


def combine(mats, weights):
    common = [k for k in mats if weights.get(k, 0) != 0]
    return sum(mats[k] * weights[k] for k in common)


def constrained(H, R, keep=None):
    if keep is None:
        return solve(H[:-1, :-1] + R, H[:-1, -1])
    x = np.zeros(len(R))
    x[keep] = solve((H[:-1, :-1] + R)[np.ix_(keep, keep)], H[:-1, -1][keep])
    return x


def components(obs, design):
    out = {}
    for name in INVERT:
        s = obs[obs.station == name]
        sig = s.scale_m.to_numpy()
        out[name] = dict(
            t=s.minute.to_numpy(),
            obs=s.level_m.to_numpy(),
            sig=sig,
            X=design[s.index] / sig[:, None],
            y=s.level_m.to_numpy() / sig,
        )
    return out


class Problem:
    def __init__(self, label):
        self.tag = label
        self.p = p = read(label + "_mesh")
        self.n = len(p)
        self.info = {"local": p.M_per_m.values, "local_500": p.M500_per_m.values}
        self.keep = np.tile(p.M500_per_m.values < 1e-11, 2)
        self.R, self.Z = regular(p)
        self.full = {}
        self.test = [{} for _ in range(4)]
        self.train = [{} for _ in range(4)]
        self.Zs = {}
        with np.load(GREENS / (label + ".npz")) as ops:
            self.B = ops["land"]
            self.land(ops["coast"])
            obs, G = wave_design(ops, 1.0)
            self.waves = components(obs, G)
            self.static = (
                wave_design(ops, 0.0)[1][obs.station == NAME] / self.waves[NAME]["sig"][:, None]
            )
        for s, b in self.waves.items():
            z = np.c_[b["X"], b["y"]]
            self.store(s, z)
            for k in range(4):
                a, t = temporal(b["t"], k)
                self.part(k, s, z, t, a)
        self.dart = read("water_settings").iloc[0].dart
        self.long = label == "long"
        if self.long:
            self.regional(2.5)

    def penalty(self, lam):
        return (lam**2 * self.R + self.Z) / self.n

    def store(self, name, Z):
        self.Zs[name] = Z
        self.full[name] = gram(Z)

    def part(self, k, name, z, test, train=None):
        if train is None:
            train = ~test
        if test.any():
            self.test[k][name] = gram(z[test])
        self.train[k][name] = gram(z[train])

    def land(self, coast_up):
        o = self.o = Obs()
        d = np.c_[self.B, o.d]
        z = o.W @ (d - o.X @ (o.H @ d))
        cv = CV(o)
        for name, idx in o.slices.items():
            self.store(name, z[idx])
        for k, h in enumerate(cv.Le):
            J = h @ d
            fold = np.flatnonzero(cv.fold == k)
            for name, idx in o.slices.items():
                jj = J[np.isin(fold, idx)]
                self.train[k][name] = (len(idx) * self.full[name] - jj.T @ jj) / (
                    len(idx) - len(jj)
                )
                if len(jj):
                    self.test[k][name] = gram(jj)
        coast = read("coast")
        u = np.c_[coast_up, coast.reported_m] / coast.scale_m.values[:, None]
        self.store("coast", u)
        # Co-locate uplift and interferometric observations in the same 18 km spatial folds.
        X, Y = points(coast).T
        cf = (np.floor(X / 18) % 2 + 2 * (np.floor(Y / 18) % 2)).astype(int)
        for k in range(4):
            self.part(k, "coast", u, cf == k)

    def regional(self, v):
        self.velocity = v
        g, meta = stf(v)
        self.meta = meta
        self.g = g
        labels, ix = np.unique(meta.station, return_inverse=True)
        self.reg_indices = [np.where(ix == k)[0] for k in range(len(labels))]
        factor = np.sqrt(len(ix) / (len(labels) * np.bincount(ix)[ix])) / meta.scale.values
        self.factor = factor
        z = np.c_[g, meta.obs] * factor[:, None]
        name = "regional"
        self.store(name, z)
        for k in range(4):
            te = ix % 4 == k
            for sets, sel in [(self.train, ~te), (self.test, te)]:
                sets[k][name] = (
                    z[sel].T @ z[sel] * (len(labels) / len(ix) / len(np.unique(ix[sel])))
                )

    def weights(self, wave=1.0, regional=1.0, only=False, dart=None):
        if dart is None:
            dart = self.dart
        a = {k: 1.0 for k in LAND}
        a["coast"] = WEAK
        if self.long:
            a["regional"] = regional
        if only:
            a = {}
        a.update({s: wave * (dart**2 if s == "DART" else 1.0) / (5 + dart**2) for s in INVERT})
        return a

    def cross(self, weights, lam, keep=None):
        R = self.penalty(lam)
        score = {}
        zero = {}
        for tr, te in zip(self.train, self.test):
            x = constrained(combine(tr, weights), R, keep)
            for name, q in te.items():
                score[name] = score.get(name, 0) + quad(x, q)
                zero[name] = zero.get(name, 0) + q[-1, -1]
        rel = {k: score[k] / max(zero[k], 1.0e-14) for k in score}
        return dict(
            land_cv=(sum(rel[k] for k in LAND[:3]) + rel["coast"] * WEAK) / (3.0 + WEAK),
            sea_cv=np.mean([rel[s] for s in INVERT]),
            reg_cv=rel.get("regional", np.nan),
            **rel,
        )

    def optimise(self, only=False, quick=False):
        grid = []
        for v in SPEEDS if self.long and not only and not quick else [2.5 if self.long else 0.0]:
            if self.long:
                self.regional(v)
            for lam, wave, reg in product(
                [0.05, 0.2] if quick else LAM2,
                [1.0] if only or quick else WG,
                RG
                if self.long and not only and not quick
                else [2.0 if self.long and not only else 0.0],
            ):
                weights = self.weights(wave, reg, only)
                e = self.cross(weights, lam)
                val = (
                    e["sea_cv"]
                    if only
                    else np.nanmean([e[k] for k in ["land_cv", "sea_cv", "reg_cv"]])
                )
                grid.append(
                    dict(lam=lam, wave=wave, reg=reg, velocity=v, dart=self.dart, cv=val, **e)
                )
            print("cv", only, v, len(grid), "best", min(a["cv"] for a in grid), flush=True)
        scores = pd.DataFrame(grid).sort_values("cv")
        save(self.tag + ("_tv" if only else "_cv"), scores)
        z = scores.iloc[0]
        if self.long:
            self.regional(z.velocity)
        return self.weights(z.wave, z.reg, only), z.lam, z

    def resample(self, x, k, rng):
        # Original residual vectors in each data space. Project the signed land residuals
        # through the same covariance and ramp removal used by the inverse.
        o = self.o
        d = o.d - self.B @ x
        r = d - o.X @ (o.H @ d)
        noise = {}
        E = np.empty((len(d), k))
        for key, ii in o.slices.items():
            if key == "GNSS":
                blocks = pd.factorize(o.g.name)[0]
            else:
                X, Y = points(o.p.iloc[ii]).T
                blocks = np.unique(np.floor(np.c_[X, Y] / 18), axis=0, return_inverse=True)[1]
            E[ii] = r[ii, None] * rng.choice([-1.0, 1.0], size=(blocks.max() + 1, k))[blocks]
        H = o.W @ (E - o.X @ (o.H @ E))
        for key, ii in o.slices.items():
            z = H[ii]
            target = np.linalg.norm((o.W @ r)[ii])
            noise[key] = z * target / np.maximum(np.linalg.norm(z, axis=0), 1.0e-20)
        for name, z in self.Zs.items():
            if name in o.slices:
                continue
            r = z[:, -1] - z[:, :-1] @ x
            if name == "coast":
                noise[name] = r[:, None] * rng.choice([-1.0, 1.0], size=(len(r), k))
            elif name == "regional":
                noise[name] = np.empty((len(r), k))
                for idx in self.reg_indices:
                    rr = r[idx].reshape(3, -1)
                    n = rr.shape[1]
                    fft = np.fft.rfft(rr, axis=1)
                    # Keep cross-component phase relations and the exact windowed power spectrum.
                    phase = np.exp(2j * np.pi * rng.random((fft.shape[1], k)))
                    phase[0] = rng.choice([-1.0, 1.0], k)
                    if n % 2 == 0:
                        phase[-1] = rng.choice([-1.0, 1.0], k)
                    noise[name][idx] = np.fft.irfft(
                        fft[:, :, None] * phase[None, :, :], n=n, axis=1
                    ).reshape(len(idx), k)
            else:
                noise[name] = r[:, None] * random_signs(self.waves[name]["t"], k, rng)
        for name, z in self.Zs.items():
            assert np.allclose(
                np.linalg.norm(noise[name], axis=0),
                np.linalg.norm(z[:, -1] - z[:, :-1] @ x),
                rtol=1e-8,
                atol=1e-8,
            )
        return noise

    def ensemble(self, x, x0, weights, P, draws, leaks, rng):
        H = combine(self.full, weights)
        Q = H[:-1, :-1] + P
        samples = draws + leaks
        rhs = H[:-1, :-1] @ np.stack([x] * draws + [x0] * leaks, axis=1)
        E = self.resample(x, samples, rng)
        for name, z in self.Zs.items():
            if weights.get(name, 0.0) > 0:
                rhs += weights[name] * (z[:, :-1].T @ E[name]) / len(z)
        R = cholesky((Q + Q.T) / 2, lower=False)
        Y = solve_triangular(R.T, rhs, lower=True)
        S = np.stack([nnls(R, y, maxiter=len(y) * 10)[0] for y in Y.T], axis=1)
        g = Q @ S - rhs
        assert g.min() > -1.0e-6 and np.max(abs(S * g)) < 1.0e-6
        return S[:, :draws], S[:, draws:]


if __name__ == "__main__":
    for name in TYPES:
        _, _, best = Problem(name).optimise()
        recorded = get(name + "_cv")
        q = pd.read_csv(RESULTS / (name + "_cv.csv"))
        print(name, "maximum score change", abs(q.cv - recorded.cv).max())
        np.testing.assert_allclose(q.cv, recorded.cv, atol=1e-7)
        params = read("settings").set_index("model").loc[name]
        np.testing.assert_allclose(
            [best.lam, best.wave, best.reg, best.velocity, best.dart],
            [params.smooth, params.tsunami, params.regional, params.speed, params.dart],
        )
