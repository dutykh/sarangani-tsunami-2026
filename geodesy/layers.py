# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Optional regeneration of the layered elastic response using the static FK program."""

import argparse, subprocess
from pathlib import Path
from functools import lru_cache
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline
from mechanics import points
from land import Obs
from search import model
from records import read, GREENS, RESULTS


def earth(kind):
    if kind == "flat":
        return np.array([[0, 260, np.sqrt(33 / 2.7 * 3), np.sqrt(33 / 2.7), 2.7, 33]])
    a = read("rigidity")[["top_km", "bottom_km", "vp", "vs", "rho", "GPa"]].to_numpy()
    # For land displacements remove water and superficial marine sediment, extrapolate upper crust to z=0.
    a = a[2:].copy()
    a[0, 0] = 0.0
    return a


@lru_cache(None)
def radial(kind, z, dk):
    earth1 = earth(kind)
    j = np.searchsorted(earth1[:, 1], z)
    assert 0 < z < earth1[-1, 0] or (kind == "flat" and z > 0)
    assert z > earth1[j, 0]
    v = np.insert(earth1, j, earth1[j], axis=0)
    v[j, 1] = z
    v[j + 1, 0] = z
    v[-1, 1] = v[-1, 0]
    # A single run per depth for all azimuths and all patches on a row.
    dist = np.r_[np.linspace(0.001, 3 * z, 80, endpoint=False), np.geomspace(3 * z, 480, 95)]
    cmd = [f"{len(v)} {j + 2} 2 1 0"]
    for a, b, vp, vs, rho, m in v:
        cmd.append(f"{b - a:.10f} {vp:.10f} {vs:.10f} {rho:.10f} 1000 500")
    cmd += ["3 1 1 .3 50 1 1 1", f"0 1 {dk} 18", str(len(dist))]
    cmd += [f"{d:10.5f}{0.0:10.5f} junk" for d in dist]
    res = subprocess.run(
        [FK], input="\n".join(cmd) + "\n", capture_output=True, text=True, check=True, cwd=RESULTS
    )
    q = np.loadtxt(res.stdout.splitlines())
    assert q.shape == (len(dist), 10) and np.isfinite(q).all(), res.stderr[-220:]
    # cm per 10^20 dyne cm to m per square km per m slip. Use the rigidity at the source.
    return CubicSpline(dist, q[:, 1:] * earth1[j, -1], axis=0)


def components(s, d, r, az, h):
    # Resolve double-couple radiation and rotate radial and transverse motion to east and north.
    t = az - s
    a = 0.5 * np.sin(r) * np.sin(2 * d)
    b = -np.sin(t) * np.sin(r) * np.cos(2 * d) + np.cos(t) * np.cos(r) * np.cos(d)
    c = -np.sin(2 * t) * np.cos(r) * np.sin(d) - np.cos(2 * t) * a
    t1 = np.cos(t) * np.sin(r) * np.cos(2 * d) + np.sin(t) * np.cos(r) * np.cos(d)
    t2 = np.cos(2 * t) * np.cos(r) * np.sin(d) - np.sin(2 * t) * a
    u = a * h[..., 0] + b * h[..., 3] + c * h[..., 6]
    rad = a * h[..., 1] + b * h[..., 4] + c * h[..., 7]
    tang = t1 * h[..., 5] + t2 * h[..., 8]
    return np.stack(
        [rad * np.sin(az) + tang * np.cos(az), rad * np.cos(az) - tang * np.sin(az), u], axis=-1
    )


def layered(p, stations, order=4, kind="local", dk=0.15):
    """Gauss quadrature on each rectangle, split at material interfaces, for unit endpoint slips."""
    G = np.zeros((len(stations), 3, len(p) * 2))
    q, w = leggauss(order)
    cuts = earth(kind)[:, 0]
    for (_, j), row in p.groupby(["sheet", "j"]):
        r0 = row.iloc[0]
        s, d, r = np.deg2rad([r0.strike, r0.dip, r0.rake])
        assert np.ptp(row.depth_km) < 1e-8
        z0 = r0.depth_km
        h = r0.width_km / 2
        a, b = z0 - h * np.sin(d), z0 + h * np.sin(d)
        zz = np.r_[a, cuts[(cuts > a + 1e-7) & (cuts < b - 1e-7)], b]
        # Parallel to strike, subdivide a long patch to limit the width/depth ratio.
        nx = max(1, int(np.ceil(r0.length_km / (1.5 * a))))
        xx = np.linspace(-0.5, 0.5, nx + 1) * r0.length_km
        along = ((xx[:-1] + xx[1:])[:, None] / 2 + np.diff(xx)[:, None] / 2 * q).ravel()
        wx = (np.diff(xx)[:, None] / 2 * w).ravel()
        uv = points(stations)[:, None, None, :] - points(row)[None, :, None, :]
        east = uv[..., 0] - along * np.sin(s)
        north = uv[..., 1] - along * np.cos(s)
        for lo, hi in zip(zz[:-1], zz[1:]):
            for z, wz in zip((lo + hi) / 2 + (hi - lo) / 2 * q, w * (hi - lo) / (2 * np.sin(d))):
                t = (z - z0) / np.tan(d)
                x = east - t * np.cos(s)
                y = north + t * np.sin(s)
                az = np.arctan2(x, y)
                dist = np.hypot(x, y)
                assert dist.max() < 480
                mag = radial(kind, round(z, 8), dk)(np.maximum(0.001, dist))
                for k, rk in enumerate((r - np.pi / 6, r + np.pi / 6)):
                    u = components(s, d, rk, az, mag)
                    G[:, :, row.index.to_numpy() + k * len(p)] += np.einsum(
                        "osij,i->ojs", u, wx * wz
                    )
    return G


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fk", default="st_fk", help="static FK executable")
    a = parser.parse_args()
    FK = Path(a.fk).resolve() if Path(a.fk).is_file() else a.fk
    RESULTS.mkdir(exist_ok=True)
    obs = Obs()
    p = model("pair", obs)[0]
    enu = layered(p, obs.p, 5, "local", 0.08)
    ref = np.load(GREENS / "layered_enu.npz")["enu"]
    print("Maximum difference in m per m of slip", abs(enu - ref).max())
    np.testing.assert_allclose(enu, ref, atol=1.0e-7)
    np.savez_compressed(RESULTS / "layered_enu.npz", enu=enu)
