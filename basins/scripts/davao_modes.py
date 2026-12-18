# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Finite-volume modes of Davao Gulf. Rigid shore; pressure-release mouth with optional outward end correction.

Run: python davao_modes.py --grids DIR [--gebco FILE] [--records DIR] [--out DIR]
DIR holds bathy.SD02.grd and bathy.SD05.grd of the JAGURS cases; FILE is the GEBCO array of gebco_subset.py;
--records names the folder of the tide-gauge records (davo_ra2_detided.csv and its two companions).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scipy import ndimage
from common import (
    BASE,
    G,
    GEBCO,
    R,
    ROOT,
    TAB,
    distance,
    globe,
    gmtgrid,
    interp,
    np,
    output_folder,
    snap,
    writecsv,
)
from scipy import sparse, signal
from scipy.sparse.linalg import eigsh


def eigensystem(x, y, h, mouth, correction, k=26):
    # The latitude cut lies north of Cape San Agustin. Only the connected interior is used.
    selx = (x > 125.3) & (x < 126.45)
    sely = (y >= mouth) & (y < 7.48)
    x = x[selx]
    y = y[sely]
    h = h[np.ix_(sely, selx)].astype(float)
    labels, _ = ndimage.label(h > 0)
    jj = abs(y - 6.61).argmin()
    ii = abs(x - 125.91).argmin()
    assert labels[jj, ii] > 0
    wet = labels == labels[jj, ii]
    # Every artificial edge away from the mouth is tested. Small cuts at capes are reported.
    boundary = dict(
        west_n=int(wet[:, 0].sum()),
        east_n=int(wet[:, -1].sum()),
        north_n=int(wet[-1].sum()),
        mouth_n=int(wet[0].sum()),
    )
    ids = np.full(h.shape, -1)
    ids[wet] = np.arange(wet.sum())
    angle = np.deg2rad((x[1] - x[0]))
    dy = R * np.deg2rad(y[1] - y[0])
    dx = R * angle * np.cos(np.deg2rad(y))
    mass = np.broadcast_to(dx[:, None] * dy, h.shape)[wet]
    row = []
    col = []
    data = []
    diagonal = np.zeros(len(mass))
    for vertical in (False, True):
        s1, s2 = (np.s_[:-1, :], np.s_[1:, :]) if vertical else (np.s_[:, :-1], np.s_[:, 1:])
        ok = wet[s1] & wet[s2]
        a = ids[s1][ok]
        b = ids[s2][ok]
        hh = 2 * h[s1][ok] * h[s2][ok] / (h[s1][ok] + h[s2][ok])
        if vertical:
            metric = R * angle * np.cos(np.deg2rad((y[:-1] + y[1:]) / 2)) / dy
        else:
            metric = dy / dx
        c = G * hh * np.broadcast_to(metric[:, None], ok.shape)[ok]
        np.add.at(diagonal, a, c)
        np.add.at(diagonal, b, c)
        row.extend([a, b])
        col.extend([b, a])
        data.extend([-c, -c])
    mouthcells = wet[0]
    diagonal[ids[0, mouthcells]] += G * h[0, mouthcells] * dx[0] / (0.5 * dy + correction * 1000.0)
    idx = np.arange(len(mass))
    row.append(idx)
    col.append(idx)
    data.append(diagonal)
    A = sparse.coo_matrix(
        (np.concatenate(data), (np.concatenate(row), np.concatenate(col))), shape=(len(mass), len(mass))
    ).tocsc()
    inv = sparse.diags(1 / np.sqrt(mass))
    B = (inv @ A @ inv).tocsc()
    # A fixed starting vector makes arbitrary mode signs the only remaining convention.
    lam, U = eigsh(B, k=k, sigma=0, which="LM", v0=np.ones(len(mass)), tol=2e-8)
    order = np.argsort(lam)
    lam = lam[order]
    U = U[:, order]
    resid = np.linalg.norm(B @ U - U * lam[None, :], axis=0) / lam
    V = U / np.sqrt(mass[:, None])
    V /= np.max(abs(V), axis=0)
    gauge = snap((x, y, h), wet, 125.6629, 7.1537, (5, 15))
    j, i, offset = gauge
    # A local average guards against a mode restricted to a single near-shore cell.
    jn, inn, dn = snap((x, y, h), wet, 125.6629, 7.1537)
    dist = distance(x[None, :], y[:, None], 125.6629, 7.1537)
    local = dist[wet] < 4000
    shelf = h[wet] < 100
    mode_data = []
    for col, T in enumerate(2 * np.pi / np.sqrt(lam) / 60):
        vec = V[:, col]
        if vec[ids[j, i]] < 0:
            vec *= -1
        frac = vec**2 * mass
        mode_data.append(
            dict(
                order=col + 1,
                period_min=T,
                gauge_relative=float(vec[ids[j, i]]),
                local_rms=np.sqrt(np.average(vec[local] ** 2, weights=mass[local])),
                energy_4km_fraction=frac[local].sum() / frac.sum(),
                energy_shallower_100m=frac[shelf].sum() / frac.sum(),
                eigen_residual=resid[col],
                wet_nodes=len(mass),
                gauge_lon=x[i],
                gauge_lat=y[j],
                gauge_depth_m=h[j, i],
                gauge_offset_km=offset,
                nearest_wet_depth_m=h[jn, inn],
                nearest_wet_offset_km=dn,
                nearest_wet_relative=vec[ids[jn, inn]],
                **boundary,
            )
        )
    shapes = np.full((len(mode_data), *h.shape), np.nan, np.float32)
    shapes[:, wet] = V.T
    return x, y, h, wet, mode_data, shapes


def observed(records, out):
    result = []
    curves = []
    for sensor in ("ras", "ra2", "rad"):
        t, z = np.loadtxt(Path(records) / f"davo_{sensor}_detided.csv", delimiter=",", skiprows=1).T
        for start, end in [(45, 360), (60, 240), (120, 360), (-119, -1)]:
            valid = (t >= start) & (t <= end) & np.isfinite(z)
            grid = np.arange(start, end + 1.0)
            v = np.interp(grid, t[valid], z[valid])
            f, p = signal.periodogram(
                v, fs=1, window="hann", detrend="linear", nfft=8192, scaling="spectrum"
            )
            test = (f >= 1 / 40) & (f <= 1 / 15)
            ix = np.flatnonzero(test)[p[test].argmax()]
            result.append(
                dict(
                    sensor=sensor,
                    start_min=start,
                    end_min=end,
                    dominant_period_min=1 / f[ix],
                    rayleigh_period_scale_min=(1 / f[ix]) ** 2 / (end - start + 1),
                    spectral_power_m2=p[ix],
                )
            )
            if start == 45:
                curves.append((sensor, 1 / f[test], p[test]))
    writecsv(out / "davao_observed_spectrum.csv", result)
    return curves


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--grids", default=BASE, help="folder holding bathy.SD02.grd and bathy.SD05.grd"
    )
    parser.add_argument(
        "--gebco",
        default=GEBCO,
        help="GEBCO elevation array written by gebco_subset.py (adds the GEBCO case)",
    )
    parser.add_argument(
        "--records",
        default=ROOT.parent / "observations/data/comparison",
        help="folder holding davo_ras, davo_ra2 and davo_rad _detided.csv (adds the observed spectrum)",
    )
    parser.add_argument("--out", default=TAB, help="folder for the tables and arrays")
    args = parser.parse_args()
    out = output_folder(args.out)
    grids = Path(args.grids)
    # Complete the gulf head and its shoreline outside the 5 arcsecond SD05 nest with its SD02 parent.
    fine = gmtgrid(grids / "bathy.SD05.grd")
    parent = gmtgrid(grids / "bathy.SD02.grd")
    x = 125.30 + np.arange(830) / 720
    y = 6.2 + np.arange(950) / 720
    h = interp(parent, x[None, :], y[:, None])
    u, v, zz = fine
    i = (x >= u[0] - 1e-9) & (x <= u[-1] + 1e-9)
    j = (y >= v[0] - 1e-9) & (y <= v[-1] + 1e-9)
    h[np.ix_(j, i)] = interp(
        fine, np.clip(x[i], u[0], u[-1])[None, :], np.clip(y[j], v[0], v[-1])[:, None]
    )
    sed = x, y, h
    table = []
    cases = [("SD05_15", sed, 3, 6.38, 0), ("SD05_10", sed, 2, 6.38, 0), ("SD05_30", sed, 6, 6.38, 0)]
    if args.gebco:
        xg, yg, z = globe(args.gebco)
        geb = (xg, yg, -z)
        cases.append(("GEBCO_15", geb, 1, 6.38, 0))
    cases += [
        ("mouth_south", sed, 3, 6.32, 0),
        ("mouth_north", sed, 3, 6.44, 0),
        ("mouth_plus5km", sed, 3, 6.38, 5),
    ]
    for case, g, s, m, c in cases:
        x, y, h = g
        a, b, hh, mask, result, sh = eigensystem(x[::s], y[::s], h[::s, ::s], m, c)
        for r in result:
            table.append(dict(case=case, mouth_lat=m, mouth_end_correction_km=c, **r))
        if case == "SD05_15":
            np.savez_compressed(
                out / "davao_shapes.npz",
                lon=a,
                lat=b,
                wet=mask,
                depth_m=hh,
                phi=sh,
                period_min=np.array([r["period_min"] for r in result]),
            )
        print(
            case,
            len(result),
            "modes; periods between 23 and 29 min:",
            [round(float(r["period_min"]), 2) for r in result if 23 < r["period_min"] < 29],
            flush=True,
        )
    writecsv(out / "davao_modes.csv", table)
    if args.records:
        observed(args.records, out)


if __name__ == "__main__":
    main()
