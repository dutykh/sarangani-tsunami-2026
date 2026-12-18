# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Signed Gaussian inversion, cap on the wet grid, volume and checkerboard operators."""

from itertools import product
import numpy as np
import pandas as pd
import clarabel as cl
from scipy import sparse
from scipy.linalg import cho_solve, cho_factor
from sea_grid import SOURCES, weights, grid, bumps, bump_field, cut, ridge_axis
from mechanics import dx, dy
from land import rms
from validation import temporal, random_signs, INVERT


def region(x, y, h):
    wet = h > 0
    a = weights(x, y) * wet
    south = (y[:, None] < 5 - 1.0e-9) + 0.5 * (abs(y[:, None] - 5) < 1.0e-9)
    return a, south


def strip(x, y):
    # Use a 15 km half-width in longitude. Half weight at the two limit rows.
    d = (x[None, :] - np.interp(y, *ridge_axis())[:, None]) * dx
    return (abs(d) < 15) * ((y[:, None] > 4.4 + 1.0e-9) + 0.5 * (abs(y[:, None] - 4.4) < 1.0e-9))


def ridge_stats(x, y, v, a, s):
    mask = a * s * strip(x, y)
    j, i = np.unravel_index(np.argmax(np.where(mask > 0, v, -np.inf)), v.shape)
    return dict(
        ridge_up_km3=np.sum(mask * np.maximum(v, 0.0)) / 1.0e3,
        ridge_net_km3=np.sum(mask * v) / 1.0e3,
        ridge_peak=v[j, i],
        ridge_lon=x[i],
        ridge_lat=y[j],
    )


def volumes(v, a, south):
    # Metres times square kilometres / 1000 gives cubic kilometres.
    return dict(
        volume_km3=np.sum(a * v) / 1e3,
        uplift_km3=np.sum(a * np.maximum(v, 0)) / 1e3,
        south_net_km3=np.sum(a * south * v) / 1e3,
        south_up_km3=np.sum(a * south * np.maximum(v, 0)) / 1e3,
        peak_m=v[a > 0].max(),
        low_m=v[a > 0].min(),
    )


def penalty(ids):
    p = SOURCES.set_index("id").loc[ids]
    indices = np.rint(np.c_[(p.lon - 124.50) / 0.1084, (p.lat - 4.4) / 0.10792]).astype(int)
    # Only water centres enter this lattice. Missing neighbours are fixed at zero.
    key = {tuple(ij): i for i, ij in enumerate(indices)}
    assert len(key) == len(ids)
    L = -4 * np.eye(len(p))
    for k, (i, j) in enumerate(indices):
        for z in [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]:
            if z in key:
                L[k, key[z]] = 1.0
    assert np.allclose(L, L.T)
    d = np.hypot((p.lon - 125.056) * dx, (p.lat - 5.5994) * dy).values
    return L, np.diag(d / d.max()), indices


def equations(block, which=None):
    # Include the observation as the last column, so the held-out score uses exactly the same row weights.
    Z = np.c_[block["X"], block["y"]]
    if which is not None:
        Z = Z[which]
    return (Z.T @ Z) / max(len(Z), 1)


def schedule(data):
    full = {s: equations(u) for s, u in data.items()}
    sets = []
    for k in range(4):
        tr = {}
        te = {}
        for s, q in data.items():
            a, b = temporal(q["t"], k)
            tr[s] = equations(q, a)
            if b.any():
                te[s] = equations(q, b)
        sets.append((tr, te))
    # Validate station transfer independently of time blocks.
    for s in INVERT:
        sets.append(({k: v for k, v in full.items() if k != s}, {s: full[s]}))
    return full, sets


def solve(grams, P, dart, keep=None):
    H = sum((dart**2 if k == "DART" else 1.0) * v for k, v in grams.items())
    Q = H[:-1, :-1] + P
    b = H[:-1, -1]
    if keep is None:
        return cho_solve(cho_factor(Q), b)
    x = np.zeros(len(Q))
    if np.any(keep):
        x[keep] = cho_solve(cho_factor(Q[np.ix_(keep, keep)]), b[keep])
    return x


def loss(q, x):
    v = np.r_[x, -1]
    return v @ q @ v


def optimise(data, ids):
    full, splits = schedule(data)
    L, D, ij = penalty(ids)
    n = len(ids)
    LL = L.T @ L / n
    DD = D.T @ D / n
    rec = []
    for alpha, beta, wt in product(
        [
            0.0025,
            0.01,
            0.04,
            0.16,
            0.64,
            2.56,
            10.24,
            20.48,
            40.96,
            81.92,
            163.84,
            327.68,
            655.36,
            1310.72,
        ],
        [
            0.0025,
            0.0125,
            0.0625,
            0.3125,
            1.5625,
            7.8125,
            15.625,
            39.0625,
            78.125,
            156.25,
            312.5,
            625.0,
        ],
        [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0],
    ):
        P = alpha**2 * LL + beta**2 * DD
        scores = []
        for tr, te in splits:
            x = solve(tr, P, wt)
            scores.append(np.mean([loss(B, x) for B in te.values()]))
        temporal_cost = np.mean(scores[:4])
        spatial = np.mean(scores[4:])
        rec.append(
            dict(
                alpha=alpha,
                beta=beta,
                dart=wt,
                cv=0.5 * (temporal_cost + spatial),
                time_cv=temporal_cost,
                gauge_cv=spatial,
                **{n: v for n, v in zip(INVERT, scores[4:])},
            )
        )
    cv = pd.DataFrame(rec).sort_values("cv")
    r = cv.iloc[0]
    P = r.alpha**2 * LL + r.beta**2 * DD
    return full, P, r.dart, cv, ij


def replicates(data, x, P, wt, k, rng, truth=None, resample=True):
    Q = P.copy()
    Y = np.zeros((len(x), k))
    base = x if truth is None else truth
    for s, o in data.items():
        X = o["X"]
        a = (wt if s == "DART" else 1.0) ** 2 / len(X)
        Q += a * X.T @ X
        if resample:
            no = (o["y"] - X @ x)[:, None] * random_signs(o["t"], k, rng)
        else:
            no = rng.normal(size=(len(X), k))
        Y += a * X.T @ ((X @ base)[:, None] + no)
    # For the linear estimate report propagated residual variation about the fit.
    # A second application of the smoother to the fit itself would contract the centre again.
    # Keep that attenuation in all actual recovery and null experiments.
    if truth is None:
        Y += (P @ x)[:, None]
    return cho_solve(cho_factor(Q), Y)


def sea_volume(ids, x):
    xx, yy, h = grid()
    a, s = region(xx, yy, h)
    v = bump_field(xx, yy, x, ids)
    vol = volumes(v, a, s)
    vol.update(ridge_stats(xx, yy, v, a, s))
    south = (yy[:, None] < 5 - 1.0e-9) & (a > 0.0)
    j, i = np.unravel_index(np.argmax(np.where(south, v, -np.inf)), v.shape)
    box = cut(xx, yy)
    vol.update(
        south_peak=v[j, i],
        south_lon=xx[i],
        south_lat=yy[j],
        crop_south_up=np.sum((a * s * np.maximum(v, 0.0))[box]) / 1.0e3,
    )
    return vol


def checkerboard(data, solution, ids, ij, P, wt, rng):
    c = SOURCES.set_index("id").loc[ids]
    result = []
    summary = []
    for b in [1, 2, 4]:
        truth = 0.20 * (1 - 2 * ((ij[:, 0] // b + ij[:, 1] // b) % 2))
        G = replicates(data, solution, P, wt, 100, rng, truth)
        Q = P.copy()
        for k, u in data.items():
            Q += u["X"].T @ u["X"] * ((wt if k == "DART" else 1.0) ** 2 / len(u["X"]))
        exact = cho_solve(cho_factor(Q), (Q - P) @ truth)
        qu = np.quantile(G, [0.025, 0.5, 0.975], axis=1)
        result.append(
            c[["lon", "lat"]]
            .reset_index()
            .assign(
                scale=b, input_m=truth, noiseless_m=exact, q025=qu[0], median_m=qu[1], q975=qu[2]
            )
        )
        for lab, s in [
            ("all", np.ones(len(c), bool)),
            ("north", c.lat.values >= 5),
            ("south", c.lat.values < 5),
        ]:
            if s.sum() < 2:
                continue

            def corr(x):
                return (
                    np.corrcoef(truth[s], x[s])[0, 1]
                    if truth[s].std() > 1e-10 and x[s].std() > 1e-10
                    else np.nan
                )

            summary.append(
                dict(
                    scale=b,
                    subset=lab,
                    n=s.sum(),
                    corr_exact=corr(exact),
                    corr_trial=np.median([corr(x) for x in G.T]),
                    rms_exact=rms(exact[s] - truth[s]),
                    rms_noisy=np.median(np.sqrt(np.mean((G[s] - truth[s, None]) ** 2, axis=0))),
                    correct_sign=np.mean(G[s] * truth[s, None] > 0),
                )
            )
    return pd.concat(result), summary


def nonpositive(grams, P, wt, ids, limit, ridge=False):
    # Enforce an upper bound on sea elevation, not just on the centre coefficients.
    # At each iteration add the maximally violated wet node from each 24 by 24 tile.
    H = sum((wt**2 if k == "DART" else 1.0) * v for k, v in grams.items())
    Q = H[:-1, :-1] + P
    c = H[:-1, -1]
    xx, yy, h = grid()
    u, v = bumps(xx, yy, ids)
    y = yy <= 5.0 + 1.0e-9
    yy = yy[y]
    h = h[y]
    v = v[:, y]
    mask = h > 0
    if ridge:
        mask &= strip(xx, yy) > 0
    ny, nx = h.shape
    z = cho_solve(cho_factor(Q), c)
    active = set()
    for k in range(80):
        gridval = (v.T * z) @ u
        violation = np.where(mask, gridval - limit, -np.inf)
        if violation.max() < 0.00001:
            break
        L = 24
        block = np.pad(violation, ((0, -ny % L), (0, -nx % L)), constant_values=-np.inf)
        a = (
            block.reshape(block.shape[0] // L, L, block.shape[1] // L, L)
            .transpose(0, 2, 1, 3)
            .reshape(block.shape[0] // L, -1, L * L)
        )
        r, s = np.where(a.max(axis=2) > 1.0e-6)
        t = a[r, s].argmax(axis=1)
        active.update(zip(L * r + t // L, L * s + t % L))
        row, col = np.array(sorted(active)).T
        C = (v[:, row] * u[:, col]).T
        settings = cl.DefaultSettings()
        settings.verbose = False
        settings.max_threads = 1
        settings.tol_gap_abs = 1.0e-9
        settings.tol_gap_rel = 1.0e-9
        settings.tol_feas = 1.0e-9
        out = cl.DefaultSolver(
            sparse.csc_matrix(np.triu(Q)),
            -c,
            sparse.csc_matrix(C),
            np.full(len(C), limit),
            [cl.NonnegativeConeT(len(C))],
            settings,
        ).solve()
        assert str(out.status) in ("Solved", "AlmostSolved"), out.status
        z = np.array(out.x)
    else:
        raise ArithmeticError("south cap refinement")
    return z


def sample_volumes(ids, draws):
    """Accumulate wet-node integrals for each residual trial, eight rows at a time."""
    x, y, h = grid()
    a, s = region(x, y, h)
    u, v = bumps(x, y, ids)
    ridge = strip(x, y)
    sums = np.zeros((4, draws.shape[1]))
    for n in range(0, len(y), 8):
        r = slice(n, n + 8)
        sel = v[:, r].max(axis=1) > 1.0e-18
        if not sel.any():
            continue
        z = (v[sel, r].T[:, :, None] * u[sel][None, :, :]).transpose(0, 2, 1) @ draws[sel]
        sub = a[r] * s[r] / 1e3
        for j, mask in enumerate((sub, sub * ridge[r])):
            sums[2 * j] += np.einsum("ji,jik->k", mask, z)
            sums[2 * j + 1] += np.einsum("ji,jik->k", mask, np.maximum(z, 0.0))
    return pd.DataFrame(
        sums.T, columns=["south_net_km3", "south_up_km3", "ridge_net_km3", "ridge_up_km3"]
    )
