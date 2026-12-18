# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Buchwald's asymmetric rectangular ridge, Figure 2, independently of a numerical section.

The ridge has depth CREST over a half-width HALF between oceans of depths LEFT and RIGHT (Buchwald 1969,
Proc. R. Soc. Lond. A 308, 343-354). The frequency equation is solved in its phase form
2 L s = (n - 1) pi + arctan(mu1 r1 / s) + arctan(mu3 r3 / s), equivalent to
(s^2 - mu1 mu3 r1 r3) tan(2 L s) = (mu1 r1 + mu3 r3) s with mu_j = H_j / H_2; the paper prints mu1 mu2 in
place of mu1 mu3 in its Eq. 2.6. A harmonic-face finite-volume solver checks the minimum group speeds.

Run: python buchwald.py [--out DIR]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import G, np, output_folder, writecsv, TAB
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq, minimize_scalar

LEFT, CREST, RIGHT, HALF = 5000.0, 2000.0, 4000.0, 100000.0


def exact(period, mode):
    omega = 2 * np.pi / (60 * period)
    bounds = omega * np.sqrt(1 / (G * CREST) - 1 / (G * np.array([LEFT, RIGHT])))
    mu = np.array([LEFT, RIGHT]) / CREST

    def phases(s):
        return (
            2 * HALF * s
            - (mode - 1) * np.pi
            - np.arctan2(mu * np.sqrt(np.maximum(bounds**2 - s * s, 0)), s).sum()
        )

    limit = min(bounds)
    if phases(limit) <= 0:
        return np.nan, np.nan, np.nan
    s = brentq(phases, 0, limit, xtol=1e-18)
    k = np.sqrt(omega**2 / (G * CREST) - s * s)
    r1, r3 = np.sqrt(bounds**2 - s * s)
    angle = 2 * HALF * s
    b = mu[0] * r1 / s
    right_value = np.cos(angle) + b * np.sin(angle)
    centre_mass = (
        HALF * (1 + b * b) + (1 - b * b) * np.sin(2 * angle) / (4 * s) + b * np.sin(angle) ** 2 / s
    )
    masses = np.array([1 / (2 * r1), centre_mass, right_value**2 / (2 * r3)])
    group = G * k / omega * np.average([LEFT, CREST, RIGHT], weights=masses)
    return group, 2 * np.pi / k / 1000, omega / k


def numerical(step, mode):
    y = np.arange(-1100000 + step / 2, 1100000, step)
    h = np.where(y < -HALF, LEFT, np.where(y > HALF, RIGHT, CREST))
    face = G * 2 * h[1:] * h[:-1] / (h[1:] + h[:-1]) / step**2
    base = np.r_[0, face] + np.r_[face, 0]
    base[[0, -1]] += 2 * G * h[[0, -1]] / step**2

    def solve(kL):
        k = kL / HALF
        vals, vec = eigh_tridiagonal(
            base + G * h * k * k,
            -face,
            select="i",
            select_range=(mode - 1, mode - 1),
            lapack_driver="stebz",
        )
        w = np.sqrt(vals[0])
        v = G * k / w * np.dot(h, vec[:, 0] ** 2)
        return v, 2 * np.pi / (60 * w), 2 * np.pi / (1000 * k)

    a, b = (1.4, 3.5) if mode == 1 else (3.4, 6.5)
    opt = minimize_scalar(
        lambda k: solve(k)[0], bounds=(a, b), method="bounded", options={"xatol": 2e-7}
    )
    return solve(opt.x)


def misprint():
    """Test the hypothetical assignment mu2 = 1 in the printed determinant.

    Use dimensionless q = omega L / sqrt(g H2), u = s L and K = k L.
    The phase of the pair (u² - mu1 r1 r3, u (mu1 r1 + mu3 r3))
    gives the fundamental branch without the poles of the tangent.
    """
    mu1, mu3 = LEFT / CREST, RIGHT / CREST
    c = np.sqrt(G * CREST)

    def K(q):
        def determinant(u):
            r1 = np.sqrt(max(0, q * q * (1 - 1 / mu1) - u * u))
            r3 = np.sqrt(max(0, q * q * (1 - 1 / mu3) - u * u))
            return 2 * u - np.arctan2(u * (mu1 * r1 + mu3 * r3), u * u - mu1 * r1 * r3)

        u = brentq(determinant, 0, q * np.sqrt(1 - 1 / mu3), xtol=1e-14)
        return np.sqrt(q * q - u * u)

    def group(period):
        q = 2 * np.pi * HALF / (c * 60 * period)
        step = q * 1e-4
        derivative = (K(q - 2 * step) - 8 * K(q - step) + 8 * K(q + step) - K(q + 2 * step)) / (
            12 * step
        )
        return c / derivative

    opt = minimize_scalar(group, bounds=(20, 45), method="bounded", options={"xatol": 1e-5})
    return dict(assumed_mu2=1, period_min=opt.x, group_m_s=opt.fun)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", default=TAB, help="folder for the tables")
    out = output_folder(parser.parse_args().out)
    trial = misprint()
    writecsv(out / "buchwald_mu2.csv", [trial])
    print("Hypothetical mu2 = 1", trial)
    records = []
    curves = []
    for m, bnd in [(1, (16, 40)), (2, (9, 21))]:
        res = minimize_scalar(
            lambda p: exact(p, m)[0], bounds=bnd, method="bounded", options={"xatol": 1e-8}
        )
        T = res.x
        cg, wav, phase = exact(T, m)
        records.append(
            dict(
                mode=m,
                method="continuity determinant",
                mesh_m=0,
                period_min=T,
                group_m_s=cg,
                wavelength_km=wav,
                published_period_min=27.6 if m == 1 else 15.4,
                published_wavelength_km=260 if m == 1 else 155,
            )
        )
        for ds in [4000, 2000, 1000, 500]:
            v, p, w = numerical(ds, m)
            records.append(
                dict(
                    mode=m,
                    method="harmonic-face finite volume",
                    mesh_m=ds,
                    period_min=p,
                    group_m_s=v,
                    wavelength_km=w,
                    published_period_min=27.6 if m == 1 else 15.4,
                    published_wavelength_km=260 if m == 1 else 155,
                )
            )
        for t in np.geomspace(3, 130, 500):
            v, w, cp = exact(t, m)
            if np.isfinite(v):
                curves.append(
                    dict(
                        mode=m, period_min=t, wavenumber_rad_km=2 * np.pi / w, phase_m_s=cp, group_m_s=v
                    )
                )
    writecsv(out / "buchwald_rectangular.csv", records)
    writecsv(out / "buchwald_rectangular_curves.csv", curves)
    for r in records:
        if r["mesh_m"] in (0, 500):
            print(
                f"mode {r['mode']}, {r['method']}{'' if r['mesh_m'] == 0 else ', mesh ' + str(r['mesh_m']) + ' m'}: "
                f"minimum group speed {r['group_m_s']:.3f} m/s at {r['period_min']:.4f} min, wavelength "
                f"{r['wavelength_km']:.2f} km (Buchwald: {r['published_period_min']} min, {r['published_wavelength_km']} km)",
                flush=True,
            )


if __name__ == "__main__":
    main()
