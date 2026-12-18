# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Non-negative slip inversion, ABIC selection and the construction of synthetic data."""
import math

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh, solve_triangular
from scipy.optimize import nnls as scipy_nnls

from files import N_NORTH


def reg_traces(D):
    """Row ranges of each (station, component) trace inside dr: station-major, then Z, N, E, then time."""
    tr = []
    r0 = 0
    for nm, n_k, _w in D["reg_idx"]:
        n_k = int(n_k)
        for q in range(3):
            tr.append((str(nm), "ZNE"[q], r0 + q * n_k, r0 + (q + 1) * n_k))
        r0 += 3 * n_k
    assert r0 == len(D["dr"])
    return tr


def tele_traces(n_rows, nt=300, names=None):
    """Row ranges of each teleseismic station trace (nt samples each)."""
    assert n_rows % nt == 0
    ns = n_rows // nt
    names = names if names is not None else [f"T{k:02d}" for k in range(ns)]
    return [(names[k], "P", k * nt, (k + 1) * nt) for k in range(ns)]


# Slip, moment and the southern share

def slip_rake(x, NS, NWIN):
    """Slip magnitude and rake per subfault: windows summed, then the two 45/135 components."""
    sc = x.reshape(NS, 2, NWIN).sum(axis=2)
    slip = np.hypot(sc[:, 0], sc[:, 1])
    rake = 90.0 + np.degrees(np.arctan2(sc[:, 1] - sc[:, 0], sc[:, 1] + sc[:, 0]))
    return slip, rake


def moment_stats(x, D, ns=None):
    """M0 (N m), Mw (Kanamori, as the seismic fits), and the percentage of M0 south of 5 N."""
    ns = D["NS"] if ns is None else ns
    slip, _ = slip_rake(x, ns, D["NWIN"])
    m = D["MU"][:ns] * D["AREA"][:ns] * slip
    m0 = float(m.sum())
    mw = 2.0 / 3.0 * (math.log10(max(m0, 1.0)) - 9.1)
    s5 = 100.0 * float(m[D["south"][:ns]].sum()) / m0 if m0 > 0 else 0.0
    return m0, mw, s5


def vr(d, p):
    return 1.0 - float(np.sum((p - d) ** 2)) / float(np.sum(d ** 2))


# Laplacian (the Lp, per rake component and time window: L = kron(Lp, I_{2 NWIN}))

def kron_LL(Lp, NWIN):
    """L^T L for L = kron(Lp, I_{2 NWIN}), as a dense matrix."""
    return np.kron(Lp.T @ Lp, np.eye(2 * NWIN))


# Non-negative least squares in Gram form minimises x'Cx/2 - b'x for x ⩾ 0.

def nnls_gram(C, b, F0=None, maxit=300, fallback=True):
    """Block principal pivoting (Kim and Park, Algorithm 16.1 with alpha = 3, backup rule (16.12)).
    Returns x, the passive set F and the number of iterations.  In floating point, very ill-conditioned
    problems (noiseless data, where ABIC selects the smallest alpha2 of its grid) can make the pivoting
    cycle. The solution is then computed by Lawson and Hanson's algorithm (SciPy's nnls) on the Cholesky
    factor R of C, since |R x - R^-T b|^2 = x'Cx - 2 b'x + const (iteration count returned as -1)."""
    try:
        return _bpp(C, b, F0, maxit)
    except RuntimeError:
        if not fallback:
            raise
    R = np.linalg.cholesky(C).T
    z = solve_triangular(R, b, trans="T", lower=False, check_finite=False)
    x, _ = scipy_nnls(R, z, maxiter=50000)
    return x, x > 0, -1


def _bpp(C, b, F0, maxit):
    n = b.size
    F = np.zeros(n, dtype=bool) if F0 is None else np.asarray(F0, dtype=bool).copy()
    alpha, beta = 3, n + 1
    bscale = max(float(np.abs(b).max()), 1e-300)
    x = np.zeros(n)
    for it in range(1, maxit + 1):
        x.fill(0.0)
        idx = np.flatnonzero(F)
        if idx.size:
            cf = cho_factor(C[np.ix_(idx, idx)], lower=False, overwrite_a=True, check_finite=False)
            x[idx] = cho_solve(cf, b[idx], check_finite=False)
        y = C @ x - b
        xs = max(float(np.abs(x).max()), 1e-300)
        bad = (F & (x < -1e-13 * xs)) | (~F & (y < -1e-12 * bscale))
        nb = int(bad.sum())
        if nb == 0:
            return np.maximum(x, 0.0), F, it
        if nb < beta:
            beta, alpha, flip = nb, 3, bad
        elif alpha >= 1:
            alpha, flip = alpha - 1, bad
        else:
            flip = np.zeros(n, dtype=bool)
            flip[np.flatnonzero(bad).max()] = True
        F ^= flip
    raise RuntimeError("block principal pivoting did not converge")


def kkt_residual(C, b, x):
    """Largest violation of the Kuhn-Tucker conditions, relative to max |b|. We need x ⩾ 0, w = b - Cx ⩽ 0 where
    x = 0, w = 0 where x > 0 (Lawson and Hanson, Eqs. 23.11-23.16)."""
    w = b - C @ x
    s = max(float(np.abs(b).max()), 1e-300)
    pos = x > 0
    v1 = float(np.abs(w[pos]).max()) if pos.any() else 0.0
    v2 = float(max(w[~pos].max(), 0.0)) if (~pos).any() else 0.0
    return max(v1, v2) / s, float(max(-x.min(), 0.0))


def qr_nnls(A, b, maxiter=50000):
    """NNLS: QR reduction when A is tall, then scipy's nnls."""
    if A.shape[0] > 2 * A.shape[1]:
        Q, R = np.linalg.qr(A, mode="reduced")
        x, _ = scipy_nnls(R, Q.T @ b, maxiter=maxiter)
        return x
    x, _ = scipy_nnls(A, b, maxiter=maxiter)
    return x


# R1-type solver (fixed smoothing) in Gram form, for a fixed operator and many data vectors

class WaveformNNLS:
    """Minimise |G x / |d| - d / |d||^2 + lam^2 |L x|^2 (+ wm^2 (mrow x - 1)^2), x ⩾ 0, for many d.
    Multiplying through by |d|^2: C = G'G + lam^2 |d|^2 L'L (+ wm^2 |d|^2 mrow mrow'), b = G'd (+ wm^2 |d|^2 mrow)."""

    def __init__(self, G, LL, lam, wm=0.0, mrow=None):
        self.G = G
        self.GG = G.T @ G
        self.LL = LL
        self.lam2 = lam * lam
        self.wm2 = wm * wm
        self.mrow = mrow

    def solve(self, d, F0=None):
        nd2 = float(d @ d)
        C = self.GG + (self.lam2 * nd2) * self.LL
        b = self.G.T @ d
        if self.wm2 > 0:
            C = C + (self.wm2 * nd2) * np.outer(self.mrow, self.mrow)
            b = b + (self.wm2 * nd2) * self.mrow
        x, F, it = nnls_gram(C, b, F0=F0)
        return x, it


# R2 evaluates ABIC through the N x N kernel H (L'L)^-1 H'.

class ABICSolver:
    """For H = H0 / n, d = d0 / n (n = |d0|, d0 = thinned data), the criterion
         ABIC(a2) = (N + P - M) log s(a2) - P log a2 + log det(H'H + a2 L'L)
    is evaluated with log det(H'H + a2 L'L) = M log a2 + log det(L'L) + sum log(1 + mu_i / a2) and
    s(a2) = sum (u_i'd)^2 / (1 + mu_i / a2), where mu_i, u_i are the eigenpairs of K = H (L'L)^-1 H'.
    Then the NNLS at the selected a2, in Gram form C = H0'H0 + a2 n^2 L'L, b = H0'd0."""

    def __init__(self, H0, Lp, NWIN):
        self.H0 = H0
        self.N, self.M = H0.shape
        nb = 2 * NWIN
        ns = Lp.shape[0]
        LpTLp = Lp.T @ Lp
        self.LL = np.kron(LpTLp, np.eye(nb))
        ev = np.repeat(np.linalg.eigvalsh(LpTLp), nb)
        self.P = int(np.sum(ev > ev.max() * 1e-10))          # rank(L'L), with the numerical rank tolerance
        if self.P != self.M:
            raise ValueError("L'L is singular: the kernel form needs full rank")
        self.logdetLL = float(np.sum(np.log(np.linalg.eigvalsh(LpTLp)))) * nb
        Z = np.linalg.solve(LpTLp, H0.reshape(self.N, ns, nb).transpose(1, 0, 2).reshape(ns, -1))
        Z = Z.reshape(ns, self.N, nb).transpose(1, 0, 2).reshape(self.N, self.M)   # H0 (L'L)^-1, row by row
        K0 = H0 @ Z.T
        K0 = 0.5 * (K0 + K0.T)
        mu0, U = eigh(K0)
        self.mu0 = np.maximum(mu0, 0.0)
        self.U = U
        self.trHH0 = float(np.sum(H0 * H0))
        self.trLL = float(np.trace(self.LL))
        self.rel = np.logspace(-6, 3, 37)
        self.HH0 = H0.T @ H0

    def abic_curve(self, d0):
        n2 = float(d0 @ d0)
        ud2 = (self.U.T @ (d0 / math.sqrt(n2))) ** 2
        mu = self.mu0 / n2
        scale = self.trHH0 / n2 / self.trLL
        alphas = scale * self.rel
        ab = np.empty(alphas.size)
        for j, a2 in enumerate(alphas):
            den = 1.0 + mu / a2
            s = float(np.sum(ud2 / den))
            ab[j] = ((self.N + self.P - self.M) * math.log(s) - self.P * math.log(a2)
                     + self.M * math.log(a2) + self.logdetLL + float(np.sum(np.log(den))))
        return alphas, ab, scale

    def solve(self, d0, F0=None):
        alphas, ab, scale = self.abic_curve(d0)
        i0 = int(np.argmin(ab))
        a2 = float(alphas[i0])
        n2 = float(d0 @ d0)
        C = self.HH0 + (a2 * n2) * self.LL
        b = self.H0.T @ d0
        x, F, it = nnls_gram(C, b, F0=F0)
        return x, {"a2": a2, "a2_rel": float(self.rel[i0]), "i0": i0, "abic_min": float(ab[i0]), "it": it,
                   "edge_min": i0 in (0, len(ab) - 1)}

    def solve_fixed(self, d0, rel, F0=None):
        """NNLS at a given relative alpha2 (alpha2 = rel x trace(H'H) / trace(L'L) with H = H0 / |d0|), i.e.
        C = H0'H0 + rel trace(H0'H0) / trace(L'L) L'L, independent of |d0|."""
        C = self.HH0 + (rel * self.trHH0 / self.trLL) * self.LL
        x, F, it = nnls_gram(C, self.H0.T @ d0, F0=F0)
        return x, it


def phase_randomise(x, rng):
    """Random phases preserve the amplitude spectrum, circular autocorrelation and L2 norm.
    The zero-frequency term is kept. For even length the Nyquist term takes a random sign."""
    n = x.size
    spec = np.fft.rfft(x)
    ph = rng.uniform(0.0, 2.0 * math.pi, size=spec.size)
    out = np.abs(spec) * np.exp(1j * ph)
    out[0] = spec[0]
    if n % 2 == 0:
        out[-1] = spec[-1] * rng.choice((-1.0, 1.0))
    return np.fft.irfft(out, n=n)


def draw_noise(res, traces, rng):
    """Phase-randomised copy of a residual vector, each trace (row range) independently."""
    out = np.empty_like(res)
    for _nm, _c, r0, r1 in traces:
        out[r0:r1] = phase_randomise(res[r0:r1], rng)
    return out


def permute_signs(res, rng):
    """Static data (one value per point): residuals permuted at random, each with a random sign."""
    return rng.permutation(res) * rng.choice((-1.0, 1.0), size=res.size)


# Reverse-test truth: northern slip plus a southern pattern scaled to a given share of the moment

def reverse_truth(x_north, x_pattern, D, share=0.12):
    """x_north: northern truth (240 subfaults x 2 rakes x NWIN).  x_pattern: a long-plane vector whose southern
    part (subfaults 241-345, all windows and both rakes) sets the pattern.  The southern part is scaled so
    that exactly `share` of the total moment lies south of 5 N (slip is homogeneous of degree one)."""
    NW = D["NWIN"]
    nb = 2 * NW
    xs = np.zeros(D["NS"] * nb)
    xs[N_NORTH * nb:] = x_pattern[N_NORTH * nb:]
    slip_s, _ = slip_rake(xs, D["NS"], NW)
    ms = float(np.sum((D["MU"] * D["AREA"] * slip_s)[N_NORTH:]))
    slip_n, _ = slip_rake(x_north, N_NORTH, NW)
    mn = float(np.sum(D["MU"][:N_NORTH] * D["AREA"][:N_NORTH] * slip_n))
    scale = share / (1.0 - share) * mn / ms
    x = np.zeros(D["NS"] * nb)
    x[:N_NORTH * nb] = x_north
    x[N_NORTH * nb:] = scale * x_pattern[N_NORTH * nb:]
    return x, scale
