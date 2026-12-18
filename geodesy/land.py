# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Land data, spatial block contrasts and the five fixed slip distributions."""

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from invert import land_design
from mechanics import points, moments
from records import ROOT, read, get, save
from elastic import Mesh, field

BEAMS = ("sb6", "sb7")


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


class Obs:
    def __init__(self):
        self.r = read("radar")
        self.g = read("gnss")
        self.c = read("locations")
        self.p = pd.concat([s[["lon", "lat"]] for s in [self.r, self.g, self.c]], ignore_index=True)
        self.d, self.X, self.W, self.slices = land_design()
        self.n = len(self.d)
        self.m = len(self.r)
        self.vec = np.vstack(
            [self.r[["e", "n", "u"]].values, np.eye(3)[["ENU".index(k) for k in self.g.component]]]
        )
        self.chol = solve_triangular(self.W, np.eye(self.n), lower=True)
        self.C = self.chol @ self.chol.T
        self.sigma = np.sqrt(np.diag(self.C))
        self.H = np.linalg.pinv(self.W @ self.X) @ self.W

    def project(self, enu):
        return np.einsum("ij,ij...->i...", self.vec, enu[: self.n])

    def evaluate(self, name, enu):
        pred = self.project(enu)
        beta = self.H @ (self.d - pred)
        res = self.d - pred - self.X @ beta
        z = self.W @ res
        assert np.max(abs((self.W @ self.X).T @ z)) < 1e-7
        score = dict(model=name)
        for b, k in self.slices.items():
            score[b + "_wrms_mm"] = 1e3 * np.sqrt(
                np.average(res[k] ** 2, weights=self.sigma[k] ** -2)
            )
            score[b + "_rms_mm"] = 1e3 * rms(res[k])
            score[b + "_chi2"] = z[k] @ z[k]
            score[b + "_nrms"] = rms(z[k])
            if b != "GNSS":
                north = k[self.r.lat.values[k] > 6.1]
                score[b + "_north61_rms_mm"] = 1e3 * rms(pred[north])
                score[b + "_north61_peak_mm"] = 1e3 * max(abs(pred[north]))
        score["chi2"] = z @ z
        score["chi2_dof_fixed"] = z @ z / (self.n - 6)
        stations = self.g[["name", "component", "lon", "lat", "value_m", "scale_m"]].assign(
            model=name, predicted=pred[self.m :], residual=res[self.m :]
        )
        ramps = [
            dict(model=name, scene=b, intercept_m=x, east_m_deg=y, north_m_deg=t)
            for b, (x, y, t) in zip(BEAMS, beta.reshape(2, 3))
        ]
        s = self.c.copy()
        s[["E", "N", "U"]] = enu[self.n :]
        s["model"] = name
        s["report_minus_U"] = s.reported_m - s.U
        rad = self.r[["scene", "lon", "lat", "obs"]].assign(
            model=name,
            elastic=pred[: self.m],
            ramp=(self.X @ beta)[: self.m],
            residual=res[: self.m],
        )
        return score, ramps, stations, s, rad


def fold_assignment(obs, block=18, shift=0):
    # Place all colocated observations in the same spatial fold. Blocks repeat every 2 by 2.
    X, Y = points(obs.p.iloc[: obs.n]).T
    return ((np.floor((X + shift) / block) % 2) + 2 * (np.floor((Y + shift) / block) % 2)).astype(
        int
    )


def project_precision(obs, keep=None):
    if keep is None:
        w = obs.W
    else:
        sub = obs.C[np.ix_(keep, keep)]
        w = solve_triangular(cholesky(sub, lower=True), np.eye(obs.n)[keep], lower=True)
    q = w @ obs.X
    keepcols = np.any(q, axis=0)
    q = np.linalg.qr(q[:, keepcols])[0]
    W = w - q @ (q.T @ w)
    return W.T @ W


class CV:
    def __init__(self, obs, block=18, shift=0):
        self.P = P = project_precision(obs)
        self.fold = fold_assignment(obs, block, shift)
        self.Le = []
        for i in range(4):
            k = np.where(self.fold == i)[0]
            # Leave-block-out contrasts after integrating out the six linear nuisance coefficients.
            L = cholesky(P[np.ix_(k, k)], lower=True)
            R = solve_triangular(L, P[k], lower=True)
            self.Le.append(R)
        assert (
            np.max(abs((P - self.Le[0].T @ self.Le[0]) - project_precision(obs, self.fold != 0)))
            < 1e-6
        )

    def grams(self, G, d):
        B = np.c_[G, d]
        full = B.T @ (self.P @ B)
        hold = [(r @ B) for r in self.Le]
        self.test = [u.T @ u for u in hold]
        self.train = [full - t for t in self.test]
        self.full = full


def quad(x, B):
    v = np.r_[x, -1.0]
    return v @ B @ v


def station_offsets():
    """Select the ground monument from NGL and four roof stations from PAGeNet."""
    stations = pd.read_csv(ROOT.parent / "observations/data/field/gnss_offsets.csv")
    rows = []
    for station in stations.itertuples():
        ground = station.station == "PGEN"
        if station.source != ("B" if ground else "A"):
            continue
        for component, value in zip("ENU", (station.east_m, station.north_m, station.up_m)):
            if pd.isna(value):
                continue
            vertical = component == "U"
            if ground:
                reported = getattr(station, "sigma_" + component.lower() + "_m")
                scale = max(0.012 if vertical else 0.008, reported)
            else:
                scale = 0.025 if vertical else 0.015
            rows.append(
                dict(
                    name=station.station,
                    component=component,
                    lon=station.lon,
                    lat=station.lat,
                    value_m=value,
                    scale_m=scale,
                )
            )
    offsets = pd.DataFrame(rows)
    pd.testing.assert_frame_equal(offsets, read("gnss"), check_exact=True)
    save("gnss", offsets)
    print(len(offsets), "GNSS offsets and scales agree")


def fixed():
    o = Obs()
    scores = []
    for name, p in get("fixed_candidates").groupby("model", sort=False):
        mesh = Mesh(name, p.to_dict("records"))
        enu = field(mesh, o.p.lon, o.p.lat, p.slip_m.to_numpy(float))
        score = o.evaluate(name, enu)[0]
        mass = moments(p, read("rigidity"))["local"] @ p.slip_m
        scores.append(dict(**score, moment_1e20=mass))
    q = pd.DataFrame(scores).set_index("model")
    save("fixed", q.reset_index())
    ref = get("fixed_misfits").set_index("model")
    ref["moment_1e20"] = (
        get("fixed_moments").query('rigidity=="local"').set_index("model").moment_1e20
    )
    cols = ["sb6_wrms_mm", "sb7_wrms_mm", "GNSS_wrms_mm", "chi2", "moment_1e20"]
    delta = (q[cols] - ref[cols]).abs().max()
    print("Maximum differences in fixed-source fits", delta.to_string(), sep="\n")
    np.testing.assert_allclose(q[cols], ref.loc[q.index, cols], rtol=2e-7, atol=2e-7)


if __name__ == "__main__":
    station_offsets()
    fixed()
