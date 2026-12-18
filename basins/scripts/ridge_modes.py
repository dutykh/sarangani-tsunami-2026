# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Locally straight long-wave ridge sections with constant deep-water continuations.

Run: python ridge_modes.py --gebco FILE [--grids DIR] [--out DIR]
FILE is the GEBCO array of gebco_subset.py; DIR holds bathy.SD02.grd of the JAGURS cases and adds the
sensitivity of the 14 min group speeds to the bathymetry.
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
    TAB,
    distance,
    globe,
    gmtgrid,
    interp,
    np,
    output_folder,
    writecsv,
)
from scipy.interpolate import PchipInterpolator
from scipy.linalg import eigh_tridiagonal
from collections import defaultdict

LAT = np.array([3.59036, 3.85, 4.2, 4.5, 4.8, 5.02, 5.20, 5.4])
LON = np.array([125.56658, 125.67, 125.70, 125.69, 125.64, 125.58, 125.61, 125.39])
axis = PchipInterpolator(LAT, LON)
LATS = np.r_[LAT[0], np.arange(3.7, 5.41, 0.1)].round(5)
WAVES = np.geomspace(8.0, 700.0, 59)  # kilometres
TARGETS = [10, 12, 14, 16, 20, 25, 30]


def section(grid, lat, width, step, extension):
    lon = float(axis(lat))
    eastgrad = float(axis.derivative()(lat)) * np.cos(np.deg2rad(lat))
    ne = 1 / np.hypot(1.0, eastgrad)
    nn = -eastgrad * ne
    d = np.arange(-round(width / step), round(width / step) + 1) * step
    p = lon + np.rad2deg(1000 * d * ne / R) / np.cos(np.deg2rad(lat))
    q = lat + np.rad2deg(1000 * d * nn / R)
    h = interp(grid, p, q)
    if np.any(~np.isfinite(h)):
        raise ValueError((lat, width))
    # Hold flanks at actual end depth. Outer nodes are distant homogeneous Dirichlet boundaries.
    n = round(extension / step)
    y = np.arange(-len(d) // 2 + 1 - n, len(d) // 2 + n + 1) * step
    assert len(y) == len(d) + 2 * n and abs(y[len(y) // 2]) < 1e-12
    return d, p, q, h, y, np.pad(h, n, mode="edge"), np.rad2deg(np.arctan(eastgrad))


def solve_section(grid, lat, width=55.0, step=0.5, extension=100.0, waves=WAVES):
    d, p, q, h, y, he, angle = section(grid, lat, width, step, extension)
    ids, n = ndimage.label(he > 0)
    modes = []
    shapes = []
    for label in range(1, n + 1):
        ix = np.flatnonzero(ids == label)
        left = ix[0] == 0
        right = ix[-1] == len(y) - 1
        if not (left or right):
            continue
        ds = step * 1000
        if left:
            ix = ix[1:]
        if right:
            ix = ix[:-1]
        if len(ix) < 12:
            continue
        v = he[ix]
        yy = y[ix]
        # Finite volumes conserve gh phi_y. Coast faces have zero flux.
        hf = 2 * v[:-1] * v[1:] / (v[:-1] + v[1:])
        face = G * hf / ds**2
        diag = np.r_[0, face] + np.r_[face, 0]
        if left:
            diag[0] += G * v[0] / ds**2
        if right:
            diag[-1] += G * v[-1] / ds**2
        cutoff = np.sqrt(G * min(([v[0]] if left else []) + ([v[-1]] if right else [])))
        side = "both" if left and right else ("west" if left else "east")
        for wav in waves:
            k = 2 * np.pi / (wav * 1000)
            lam, vec = eigh_tridiagonal(
                diag + G * v * k * k,
                -face,
                select="i",
                select_range=(0, min(5, len(ix) - 1)),
                lapack_driver="stebz",
            )
            for m, (ww, phi) in enumerate(zip(np.sqrt(np.maximum(lam, 0)), vec.T)):
                prob = phi**2
                cp = ww / k
                cg = G * k * np.dot(v, prob) / ww
                if phi[np.argmax(abs(phi))] < 0:
                    phi = -phi
                tail = float(np.sum(prob[np.abs(yy) > width]))
                core = float(np.sum(prob[np.abs(yy) <= 35]))
                trapped = bool(cp < cutoff and core >= 0.50)
                row = dict(
                    lat=lat,
                    axis_lon=float(axis(lat)),
                    axis_bearing_deg=angle,
                    side=side,
                    order=m,
                    wavelength_km=wav,
                    k_rad_m=k,
                    omega_rad_s=ww,
                    period_min=2 * np.pi / ww / 60,
                    phase_m_s=cp,
                    group_m_s=cg,
                    flank_cutoff_m_s=cutoff,
                    core_mass_fraction=core,
                    exterior_mass_fraction=tail,
                    trapped=int(trapped),
                )
                modes.append(row)
                if trapped:
                    shape = np.full(len(y), np.nan, np.float32)
                    shape[ix] = phi / np.max(abs(phi))
                    shapes.append((len(modes) - 1, shape))
    return (d, p, q, h, y, angle), modes, shapes


def at_period(modes, targets=TARGETS):
    by = defaultdict(list)
    for r in modes:
        by[(r["side"], r["order"])].append(r)
    result = []
    for (side, order), a in by.items():
        a.sort(key=lambda z: z["period_min"])
        periods = np.array([q["period_min"] for q in a])
        for t in targets:
            j = np.searchsorted(periods, t)
            if not 0 < j < len(a) or not (a[j - 1]["trapped"] and a[j]["trapped"]):
                continue

            def val(k):
                return np.interp(t, periods[j - 1 : j + 1], [a[j - 1][k], a[j][k]])

            result.append(
                dict(
                    lat=a[0]["lat"],
                    side=side,
                    order=order,
                    period_min=t,
                    group_m_s=val("group_m_s"),
                    phase_m_s=val("phase_m_s"),
                    wavelength_km=val("wavelength_km"),
                    core_mass_fraction=val("core_mass_fraction"),
                )
            )
    return result


def primary_branch(rows_, t, order=0):
    a = [r for r in rows_ if r["period_min"] == t and r["order"] == order]
    if not a:
        return None
    return min(a, key=lambda r: ["both", "east", "west"].index(r["side"]))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--gebco", default=GEBCO, help="GEBCO elevation array written by gebco_subset.py"
    )
    parser.add_argument(
        "--grids", default=BASE, help="folder holding bathy.SD02.grd (adds the SD02 sensitivity)"
    )
    parser.add_argument("--out", default=TAB, help="folder for the tables and arrays")
    args = parser.parse_args()
    out = output_folder(args.out)
    x, y, z = globe(args.gebco)
    grid = x, y, -z
    variants = [
        ("base", 55, 0.5, 100, grid),
        ("quarter_km", 55, 0.25, 100, grid),
        ("long_tail", 55, 0.5, 160, grid),
        ("wider_section", 65, 0.5, 100, grid),
    ]
    if args.grids:
        variants.append(("SD02", 55, 0.5, 100, gmtgrid(Path(args.grids) / "bathy.SD02.grd")))
    curves = []
    periods = []
    profile = []
    shape_arrays = {}
    numeric = []
    for lat in LATS:
        geom, r, sh = solve_section(grid, lat)
        d, p, q, h, wide, a = geom
        profile.extend(
            dict(section_lat=lat, cross_km=s, lon=u, lat=v, depth_m=w, bearing_deg=a)
            for s, u, v, w in zip(d, p, q, h)
        )
        shape_arrays[f"lat_{lat:.5f}_row"] = np.array([n + len(curves) for n, _ in sh], np.int32)
        shape_arrays[f"lat_{lat:.5f}_phi"] = np.array([phi for _, phi in sh], np.float32)
        curves.extend(r)
        periods.extend(at_period(r))
        if np.min(abs(lat - np.array([4.2, 4.5, 4.8, 5.2]))) < 0.01:
            for variant, w, s, e, gg in variants:
                rr = r if variant == "base" else solve_section(gg, lat, w, s, e)[1]
                pp = primary_branch(at_period(rr, [14]), 14)
                numeric.append(
                    dict(
                        section_lat=lat,
                        variant=variant,
                        group_14m_m_s=pp["group_m_s"] if pp else None,
                        side=pp["side"] if pp else "",
                    )
                )
    writecsv(out / "ridge_profiles.csv", profile)
    writecsv(out / "ridge_dispersion.csv", curves)
    writecsv(out / "ridge_at_period.csv", periods)
    writecsv(out / "ridge_sensitivity.csv", numeric)
    np.savez_compressed(out / "ridge_mode_shapes.npz", cross_km=wide, **shape_arrays)
    path = []
    for t in TARGETS:
        for low, hi in [(4.2, 5.3), (LAT[0], 5.4)]:
            lats = LATS[(LATS >= low) & (LATS <= hi)]
            vv = [primary_branch([r for r in periods if r["lat"] == la], t) for la in lats]
            speeds = np.array([v["group_m_s"] if v else np.nan for v in vv])
            ds = distance(axis(lats[:-1]), lats[:-1], axis(lats[1:]), lats[1:])
            good = np.isfinite(speeds[:-1] + speeds[1:])
            ti = np.sum(ds[good] * (1 / speeds[:-1][good] + 1 / speeds[1:][good]) / 2) / 60
            path.append(
                dict(
                    period_min=t,
                    lat_from=hi,
                    lat_to=low,
                    total_km=ds.sum() / 1000,
                    resolved_km=ds[good].sum() / 1000,
                    integrated_min=ti,
                    missing_sections=" ".join(f"{la:.2f}" for la, v in zip(lats, vv) if v is None),
                    group_min=np.nanmin(speeds),
                    group_max=np.nanmax(speeds),
                )
            )
    writecsv(out / "ridge_energy_times.csv", path)
    for la in (5.2, 4.8, 4.5, 4.2):
        row = primary_branch([r for r in periods if abs(r["lat"] - la) < 1e-9], 14)
        print(
            f"{la:.1f} N: 14 min group speed {row['group_m_s']:.1f} m/s ({row['side']} branch)"
            if row
            else f"{la:.1f} N: no trapped 14 min branch",
            flush=True,
        )
    for r in path:
        if r["period_min"] == 14:
            print(
                f"14 min energy from {r['lat_from']:.2f} N to {r['lat_to']:.2f} N: {r['integrated_min']:.1f} min over {r['resolved_km']:.1f} of {r['total_km']:.1f} km"
                + (
                    f" (no trapped branch at {r['missing_sections']} N)"
                    if r["missing_sections"]
                    else ""
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
