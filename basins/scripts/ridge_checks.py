# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Independent constant-flank ridge check, group derivative check, and cross-ridge modal profiles."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import G, TAB, np, output_folder, writecsv
from scipy.optimize import brentq
from scipy.linalg import eigh_tridiagonal


def slab(k, a, h1, h2):
    # Interface continuity gives h1*q*tan(q*a)=h2*alpha for the even fundamental.
    qhi = min(np.pi / (2 * a), k * np.sqrt(h2 / h1 - 1))

    def f(q):
        alpha = np.sqrt(max(0, k * k - h1 / h2 * (k * k + q * q)))
        return h1 * q * np.tan(q * a) - h2 * alpha

    q = brentq(f, 0, qhi * (1 - 1e-10), xtol=1e-16)
    return np.sqrt(G * h1 * (k * k + q * q))


def checks():
    k = 2 * np.pi / 70000
    h1 = 200.0
    h2 = 4000.0
    a = 15000.0
    om = slab(k, a, h1, h2)
    dk = 0.0001 * k
    cg = (slab(k + dk, a, h1, h2) - slab(k - dk, a, h1, h2)) / (2 * dk)
    rec = []
    for ds in (1000.0, 500.0, 250.0):
        yy = np.arange(-120000 + ds / 2, 120000, ds)
        h = np.where(abs(yy) < a, h1, h2)
        c = G * 2 * h[1:] * h[:-1] / (h[1:] + h[:-1]) / ds**2
        diag = np.r_[0, c] + np.r_[c, 0] + G * h * k * k
        diag[[0, -1]] += 2 * G * h2 / ds**2
        lam, v = eigh_tridiagonal(diag, -c, select="i", select_range=(0, 0))
        comp = np.sqrt(lam[0])
        group = G * k * np.sum(h * v[:, 0] ** 2) / comp
        rec.append(
            dict(
                step_m=ds,
                exact_period_min=2 * np.pi / om / 60,
                relative_omega_error=comp / om - 1,
                exact_group_m_s=cg,
                numeric_group_m_s=group,
                relative_group_error=group / cg - 1,
            )
        )
    assert abs(rec[-1]["relative_omega_error"]) < abs(rec[0]["relative_omega_error"]) / 8
    assert abs(rec[-1]["relative_group_error"]) < 0.002
    writecsv(TAB / "ridge_exact_check.csv", rec)


if __name__ == "__main__":
    output_folder(TAB)
    checks()
