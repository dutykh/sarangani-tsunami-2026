# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Teleseismic P alone, P with land observations and all seismic and land data."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from files import MODELS, N_NORTH, NS, WORK, records, save_csv
from inversion import WaveformNNLS, kron_LL, moment_stats, nnls_gram, slip_rake, vr
from operators import geometry, land, load_reg, teleseismic


@dataclass(frozen=True)
class Case:
    dataset: str
    windows: int
    stations: int
    smoothing: float
    weight: float
    draws: int
    stream: int
    suffix: str = ""

    @property
    def name(self):
        return f"{self.dataset}_{self.windows}_windows{self.suffix}"


# Seed stream identifiers preserve the random sequences for each experiment.
CASES = [
    Case("teleseismic", 4, 25, .03, 0., 1000, 25030),
    Case("teleseismic", 8, 25, .03, 0., 300, 25037),
    Case("teleseismic_geodetic", 4, 22, .01, .3, 500, 150),
    Case("teleseismic_geodetic", 8, 22, .01, .3, 300, 150),
    Case("all_data", 4, 22, .01, .3, 500, 250),
    Case("all_data", 8, 22, .01, .3, 300, 250),
    Case("teleseismic", 4, 22, .03, 0., 500, 22030, "_22"),
    Case("teleseismic", 4, 25, .3, 0., 300, 25300, "_smooth"),
]


class Problem:
    """Each data block has unit norm after weighting. The norm changes with every draw."""
    def __init__(self, case):
        self.case = case
        nw = case.windows
        self.D = geometry(nw)
        self.tele = teleseismic(nw, case.stations)
        self.cols = {n: n*2*nw for n in (NS, N_NORTH)}
        self.ll = {n: kron_LL(self.D["Lp"][:n, :n], nw) for n in self.cols}
        self.g, self.d, self.weights = {}, {}, {}
        self.add("teleseismic", self.tele["Gt"], self.tele["dt"], 1.)
        if case.dataset == "teleseismic":
            self.wave = {n: WaveformNNLS(self.g["teleseismic"][:, :cols], self.ll[n], case.smoothing)
                         for n, cols in self.cols.items()}
            return
        a = self.static = land(nw)
        for key, tag, weight in (("GNSS", "g", 1.), ("radar", "i", 1.), ("uplift", "u", .3)):
            sig = a["s"+tag]
            self.add(key, a["G"+tag] / sig[:, None], a["d"+tag] / sig, weight)
        if case.dataset == "all_data":
            reg = load_reg(nw, "joint")
            self.add("regional", reg["Gr"], reg["dr"], 1.)
            self.D.update(reg_idx=reg["reg_idx"], dr=reg["dr"])
        self.gram = {k: g.T @ g for k, g in self.g.items()}
        self.rhs = {k: g.T @ self.d[k] for k, g in self.g.items()}

    def add(self, key, g, d, weight):
        self.g[key], self.d[key], self.weights[key] = g, d, weight

    def solve(self, n=NS, data=None, warm=None, weight=None, keep=None):
        """The optional keep mask selects the training rows of the teleseismic block."""
        if self.case.dataset == "teleseismic":
            d = self.d if data is None else data
            return self.wave[n].solve(d["teleseismic"], F0=warm)[0]
        count = self.cols[n]
        c = self.case.smoothing**2 * self.ll[n]
        b = np.zeros(count)
        for k, w in self.weights.items():
            d = self.d[k] if data is None else data[k]
            if keep is not None and k == "teleseismic":
                g, d = self.g[k][keep, :count], d[keep]
                gg, gd = g.T @ g, g.T @ d
            else:
                gg = self.gram[k][:count, :count]
                gd = self.rhs[k][:count] if data is None else self.g[k][:, :count].T @ d
            factor = w*w / float(d @ d)
            c += factor * gg
            b += factor * gd
        wm = self.case.weight if weight is None else weight
        if wm:
            m = self.D["mrow"][:count]
            c += wm**2 * np.outer(m, m)
            b += wm**2 * m
        return nnls_gram(c, b, F0=warm)[0]

    def scores(self, x, xn, data):
        result = {}
        for k in self.g:
            prefix = "VR_" if len(self.g) == 1 else f"VR_{k}_"
            result[prefix + "extended_plane"] = vr(data[k], self.g[k] @ x)
            result[prefix + "ended_at_5N"] = vr(data[k], self.g[k][:, :len(xn)] @ xn)
        return result

    def summary(self):
        x, xn = self.solve(), self.solve(N_NORTH)
        m0, mw, south = moment_stats(x, self.D)
        row = dict(case=self.case.name, stations=self.case.stations, smoothing=self.case.smoothing,
                   weight=self.case.weight, M0_Nm=m0, Mw=mw, south_percent=south, **self.scores(x, xn, self.d))
        if self.case.dataset != "teleseismic":
            model = ("model_all_data.csv" if self.case.dataset == "all_data"
                     else "model_tele_geodetic_no_regional.csv")
            slip, _ = slip_rake(x, NS, self.case.windows)
            ref = np.array([float(r["slip_m"]) for r in records(MODELS / model)])
            row["baseline_correlation"] = np.corrcoef(slip, ref)[0, 1]
        return row


if __name__ == "__main__":
    start = perf_counter()
    rows = []
    for case in CASES:
        rows.append(Problem(case).summary())
        print(rows[-1], flush=True)
    save_csv(WORK / "seismic_fits.csv", rows)
    print(f"Teleseismic and joint fits took {perf_counter()-start:.1f} s")

