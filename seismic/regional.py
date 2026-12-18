# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Fit the regional waveforms with fixed smoothing (R1) and ABIC selection (R2)."""
import math
from time import perf_counter

import numpy as np
from scipy.optimize import nnls

from files import MODELS, N_NORTH, NS, WORK, records, save_csv
from inversion import (ABICSolver, WaveformNNLS, kkt_residual, kron_LL, moment_stats,
                       qr_nnls, reverse_truth, slip_rake, vr)
from operators import load_reg, openings


def direct_abic(D, n):
    """Evaluate the Gaussian ABIC at all 37 smoothing weights, then impose positivity."""
    nw = D["NWIN"]
    d = D["dr"][::10]
    norm = np.linalg.norm(d)
    h = D["Gr"][::10, :2*n*nw] / norm
    d = d / norm
    l = np.kron(D["Lp"][:n, :n], np.eye(2 * nw))
    ll, hh, hd = l.T @ l, h.T @ h, h.T @ d
    ev = np.linalg.eigvalsh(ll)
    rank = int(np.sum(ev > ev.max() * 1e-10))
    dof = len(d) + rank - h.shape[1]
    scale = np.trace(hh) / np.trace(ll)
    rows = []
    for a2 in scale * np.logspace(-6, 3, 37):
        a = hh + a2 * ll
        c = np.linalg.cholesky(a)
        mean = np.linalg.solve(a, hd)
        misfit = np.sum((d - h @ mean)**2) + a2 * np.sum((l @ mean)**2)
        abic = dof * math.log(misfit) - rank * math.log(a2) + 2 * np.sum(np.log(np.diag(c)))
        rows.append(dict(alpha2=a2, relative=a2/scale, ABIC=abic, VR_mean=vr(d, h @ mean)))
    save_csv(WORK / f"abic_curve_{n}.csv", rows)
    best = min(rows, key=lambda r: r["ABIC"])
    a2 = best["alpha2"]
    x, _ = nnls(np.vstack([h, math.sqrt(a2) * l]), np.r_[d, np.zeros(len(l))], maxiter=50000)
    if n == NS:
        # Project the posterior covariance onto the direction of the mean slip.
        a = hh + a2 * ll
        mean = np.linalg.solve(a, hd)
        misfit = np.sum((d - h @ mean)**2) + a2 * np.sum((l @ mean)**2)
        cov = (misfit / dof) * np.linalg.inv(a)
        t = np.repeat(np.eye(2*n), nw, axis=1)
        sc, cc = (t @ mean).reshape(n, 2), t @ cov @ t.T
        sm, rm = slip_rake(mean, n, nw)
        sn, rn = slip_rake(x, n, nw)
        out = []
        for i in range(n):
            g = sc[i] / max(sm[i], 1e-9)
            std = math.sqrt(max(g @ cc[2*i:2*i+2, 2*i:2*i+2] @ g, 0.))
            out.append(dict(lon=f'{D["lon"][i]:.4f}', lat=f'{D["lat"][i]:.4f}',
                            depth_sl_km=f'{D["dep"][i]:.2f}', slip_mean_m=f"{sm[i]:.3f}",
                            slip_std_m=f"{std:.3f}", rake_mean=f"{rm[i]:.1f}",
                            slip_nnls_m=f"{sn[i]:.3f}", rake_nnls=f"{rn[i]:.1f}"))
        save_csv(WORK / "abic_R2_long.csv", out)
    return x, best["relative"]


def fit(D, n, name, x, **extra):
    m0, mw, south = moment_stats(x, D, n)
    slip, _ = slip_rake(x, n, D["NWIN"])
    g, d = D["Gr"][:, :len(x)], D["dr"]
    return dict(model=name, n_subfaults=n, windows=D["NWIN"], M0_Nm=m0, Mw=mw,
                south_percent=south, vr_full=vr(d, g @ x), vr_thin10=vr(d[::10], g[::10] @ x),
                max_slip_m=slip.max(), **extra)


def late(D, x, model):
    """Apportion moment by window opening time before summing over windows."""
    t = openings(D)
    u, v = x.reshape(NS, 2, D["NWIN"]).transpose(1, 0, 2)
    m = (D["MU"] * D["AREA"])[:, None] * np.hypot(u, v)
    sel = t >= 50
    return dict(model=model, north_last_s=t[:N_NORTH].max(), south_last_s=t[N_NORTH:].max(),
                late_percent=100*m[sel].sum()/m.sum(),
                south_of_late_percent=100*m[sel & D["south"][:, None]].sum()/m[sel].sum())


def main():
    start = perf_counter()
    D = load_reg()
    rows, times, vectors = [], [], {}
    for n, plane in ((NS, "full"), (N_NORTH, "north")):
        g, d = D["Gr"][:, :8*n], D["dr"]
        lp = D["Lp"][:n, :n]
        norm = np.linalg.norm(d)
        l = np.kron(lp, np.eye(8))
        r1 = qr_nnls(np.vstack([.03*l, g/norm]), np.r_[np.zeros(len(l)), d/norm])
        r2, relative = direct_abic(D, n)
        wave = WaveformNNLS(g, kron_LL(lp, 4), .03)
        kernel = ABICSolver(g[::10], lp, 4)
        y, info = kernel.solve(d[::10])
        assert np.isclose(info["a2_rel"], relative)
        for label, x, check, c, b in (
            ("R1", r1, wave.solve(d)[0], wave.GG + .03**2*(d@d)*wave.LL, g.T @ d),
            ("R2", r2, y, kernel.HH0 + info["a2"]*(d[::10]@d[::10])*kernel.LL, g[::10].T @ d[::10]),
        ):
            err = np.max(np.abs(check - x))
            kkt = kkt_residual(c, b, check)
            if err > 1e-8 or max(kkt) > 1e-8:
                raise ArithmeticError(f"{label} solution mismatch {err}, KKT residual {kkt}")
            rec = fit(D, n, label, x, relative_alpha2=relative if label == "R2" else "")
            rows.append(rec)
            vectors[f"{label}_{plane}"] = x
            if plane == "full":
                times.append(late(D, x, label))
                file, key = (("model_R1_regional_only.csv", "slip_m") if label == "R1"
                             else ("abic_R2_long.csv", "slip_nnls_m"))
                ref = [float(r[key]) for r in records(MODELS / file)]
                np.testing.assert_array_equal(np.around(slip_rake(x, n, 4)[0], 3), ref)
            print(rec, f"max difference {err:.2g} m, KKT residual {kkt[0]:.2g}", flush=True)
        del wave, kernel
    np.savez(WORK / "regional_slip.npz", **vectors)
    for nw, n, plane in ((4, N_NORTH, "north"), (8, N_NORTH, "north"), (8, NS, "full")):
        refit = load_reg(nw, plane)
        op = WaveformNNLS(refit["Gr"], kron_LL(refit["Lp"][:n, :n], nw), .03)
        x, _ = op.solve(refit["dr"])
        rows.append(fit(refit, n, "R1 refitted lags", x))
        print(rows[-1], flush=True)
    save_csv(WORK / "regional_fits.csv", rows)
    save_csv(WORK / "late_moment.csv", times)
    rev, scale = reverse_truth(vectors["R1_north"], vectors["R1_full"], D)
    print("Reverse source M0, Mw, southern percentage, scale", *moment_stats(rev, D), scale)
    print(f"Regional fits took {perf_counter()-start:.1f} s")


if __name__ == "__main__":
    main()

