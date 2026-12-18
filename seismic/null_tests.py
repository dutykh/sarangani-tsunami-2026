# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Rebuild the phase-randomised nulls, reverse tests and regional calibration."""
import argparse
import multiprocessing as mp
from time import perf_counter

import numpy as np

from files import NS, N_NORTH, WORK, save_csv
from inversion import (ABICSolver, WaveformNNLS, draw_noise, kron_LL, moment_stats, permute_signs,
                       reg_traces, reverse_truth, tele_traces, vr)
from joint import CASES, Problem
from operators import load_reg


class Regional:
    """Use the same lags, weights and global thinning indices for every regional draw."""
    def __init__(self, name, vectors):
        self.D = load_reg()
        g, d, lp = self.D["Gr"], self.D["dr"], self.D["Lp"]
        self.traces = reg_traces(self.D)
        self.wave, self.abic, self.fixed = {}, {}, {}
        for n in (NS, N_NORTH):
            self.wave[n] = WaveformNNLS(g[:, :8*n], kron_LL(lp[:n, :n], 4), .03)
            self.abic[n] = ABICSolver(g[::10, :8*n], lp[:n, :n], 4)
            self.fixed[n] = self.abic[n].solve(d[::10])[1]["a2_rel"]
        calibration = name.startswith("calibration")
        truth = "R2" if name == "regional_r2truth" else "R1"
        share = int(name[-2:]) if calibration else 12
        self.stream = 900 + 10 * share if calibration else (1 if truth == "R1" else 2)
        self.count = 300 if calibration else (1000 if truth == "R1" else 500)
        self.tests = ("calibration",) if calibration else ("null", "reverse")
        xn = vectors[f"{truth}_north"]
        xr, _ = reverse_truth(xn, vectors["R1_full"], self.D, share=share/100)
        self.signal = [g[:, :len(xn)] @ xn, g @ xr]
        self.res = [d - self.signal[0], d - g @ vectors[f"{truth}_full"]]
        self.warm = {}
        for test in self.tests:
            j = int(test != "null")
            base = self.signal[j]
            if calibration:
                # All three intermediate shares use the same initial active set as the 12% test.
                base = g @ reverse_truth(xn, vectors["R1_full"], self.D)[0]
            self.warm[test] = {key: x > 0 for key, x in self.fit(base, {}).items()}

    def fit(self, d, warm):
        out = {}
        for n in self.wave:
            out["R1", n] = self.wave[n].solve(d, F0=warm.get(("R1", n)))[0]
            out["R2", n] = self.abic[n].solve(d[::10], F0=warm.get(("R2", n)))[0]
            out["R2_fixed", n] = self.abic[n].solve_fixed(
                d[::10], self.fixed[n], F0=warm.get(("R2_fixed", n)))[0]
        return out

    def draw(self, test, rng):
        j = int(test != "null")
        d = self.signal[j]
        if rng is not None:
            d = d + draw_noise(self.res[j], self.traces, rng)
        models = self.fit(d, self.warm[test])
        row = {}
        for label in ("R1", "R2", "R2_fixed"):
            stride = 1 if label == "R1" else 10
            g = self.D["Gr"][::stride]
            _, mw, pct = moment_stats(models[label, NS], self.D)
            row[f"{label}_south_percent"] = pct
            row[f"{label}_Mw"] = mw
            for n, plane in ((NS, "extended_plane"), (N_NORTH, "ended_at_5N")):
                row[f"{label}_VR_{plane}"] = vr(d[::stride], g[:, :8*n] @ models[label, n])
        return row


class Seismic:
    """A northern source on each operator, with the R1 southern pattern in the reverse test."""
    def __init__(self, case, vectors):
        self.tests = ("null", "reverse")
        self.stream, self.count = case.stream, case.draws
        p = self.problem = Problem(case)
        x, xn = p.solve(), p.solve(N_NORTH)
        pattern = vectors["R1_full"].reshape(NS, 2, 4)
        pattern = np.pad(pattern, ((0, 0), (0, 0), (0, case.windows-4))).ravel()
        xr, _ = reverse_truth(xn, pattern, p.D, share=.12)
        self.traces = {"teleseismic": tele_traces(len(p.d["teleseismic"]), p.tele["nt"])}
        if "regional" in p.g:
            self.traces["regional"] = reg_traces(p.D)
        self.signal, self.res, self.warm = {}, {}, {}
        for test, source, fitted in (("null", xn, xn), ("reverse", xr, x)):
            signal = {k: g[:, :len(source)] @ source for k, g in p.g.items()}
            self.signal[test] = signal
            self.res[test] = {k: p.d[k] - g[:, :len(fitted)] @ fitted for k, g in p.g.items()}
            self.warm[test] = {n: p.solve(n, signal) > 0 for n in p.cols}

    def draw(self, test, rng):
        p = self.problem
        data = self.signal[test].copy()
        if rng is not None:
            # Draw in block order, even though the CSV presents the two wave blocks together.
            for k, residual in self.res[test].items():
                noise = (draw_noise(residual, self.traces[k], rng) if k in self.traces
                         else permute_signs(residual, rng))
                data[k] = data[k] + noise
        x, xn = (p.solve(n, data, self.warm[test][n]) for n in (NS, N_NORTH))
        _, mw, pct = moment_stats(x, p.D)
        scores = p.scores(x, xn, data)
        if "regional" in p.g:
            for key in ("GNSS", "radar", "uplift"):
                for plane in ("extended_plane", "ended_at_5N"):
                    col = f"VR_{key}_{plane}"
                    scores[col] = scores.pop(col)
        return dict(south_percent=pct, Mw=mw, **scores)


def one_draw(args):
    test, draw = args
    rng = None
    if draw:
        rng = np.random.default_rng([20261214, experiment.stream, int(test != "null"), draw])
    return dict(test=test, draw=draw, **experiment.draw(test, rng))


def main():
    global experiment
    regional = ["regional", "regional_r2truth", "calibration_03", "calibration_06", "calibration_09"]
    cases = {c.name: c for c in CASES}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", choices=regional + list(cases), nargs="+", default=regional + list(cases))
    parser.add_argument("--draws", type=int, help="Limit each ensemble to the first N noisy draws")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    if args.draws is not None and args.draws < 0:
        parser.error("--draws must be non-negative")
    with np.load(WORK / "regional_slip.npz") as f:
        vectors = dict(f)
    for name in args.cases:
        start = perf_counter()
        experiment = Regional(name, vectors) if name in regional else Seismic(cases[name], vectors)
        count = experiment.count if args.draws is None else min(args.draws, experiment.count)
        jobs = [(test, i) for test in experiment.tests for i in range(count+1)]
        setup = perf_counter() - start
        if args.workers == 1:
            rows = list(map(one_draw, jobs))
        else:
            # A fork shares the read-only waveform and Gram matrices across workers.
            with mp.get_context("fork").Pool(args.workers) as pool:
                rows = pool.map(one_draw, jobs, chunksize=2)
        save_csv(WORK / "null_tests" / f"{name}.csv", rows, 7)
        print(f"{name}, {count} noisy draw{'s' if count != 1 else ''} per test, {setup:.2f} s setup, "
              f"{perf_counter()-start:.2f} s total", flush=True)
        del experiment


if __name__ == "__main__":
    main()

