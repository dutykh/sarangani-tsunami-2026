# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Local group-speed minima and fixed-frequency packet delays through a spatially varying ridge."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scipy import ndimage
from common import (
    BASE,
    GEBCO,
    G,
    TAB,
    distance,
    globe,
    gmtgrid,
    np,
    pixel_index,
    port,
    rows,
    writecsv,
    output_folder,
)
from ridge_modes import axis, section, solve_section
from ridge_transport import weighted
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize_scalar


class Flank:
    def __init__(self, h, y, left, right, step):
        if left:
            h, y = h[1:], y[1:]
        if right:
            h, y = h[:-1], y[:-1]
        self.h = h
        self.y = y
        self.side = "both" if left and right else "west" if left else "east"
        self.cut = np.sqrt(G * min(([h[0]] if left else []) + ([h[-1]] if right else [])))
        self.b = G * h
        ds = 1000 * step
        face = G * 2 * h[:-1] * h[1:] / (h[:-1] + h[1:]) / ds**2
        diag = np.r_[0, face] + np.r_[face, 0]
        if left:
            diag[0] += self.b[0] / ds**2
        if right:
            diag[-1] += self.b[-1] / ds**2
        self.diag = diag / self.b
        self.off = -face / np.sqrt(self.b[1:] * self.b[:-1])
        self.core = abs(y) <= 35

    def at(self, period, count=2):
        omega = 2 * np.pi / (60 * period)
        l, u = eigh_tridiagonal(
            self.diag - omega**2 / self.b,
            self.off,
            select="i",
            select_range=(0, count - 1),
            lapack_driver="stebz",
            check_finite=False,
        )
        result = []
        for n, e in enumerate(l):
            if e >= 0:
                continue
            k = np.sqrt(-e)
            cp = omega / k
            mass = u[:, n] ** 2 / self.b
            mass /= mass.sum()
            core = mass[self.core].sum()
            cg = k * np.dot(self.b, mass) / omega
            result.append(
                (
                    n + 1,
                    dict(
                        period_min=period,
                        group_m_s=cg,
                        phase_m_s=cp,
                        wavelength_km=2 * np.pi / (1000 * k),
                        core_fraction=core,
                        effective_cells=1 / np.dot(mass, mass),
                        trapped=bool(cp < self.cut and core >= 0.5),
                    ),
                    mass,
                )
            )
        return result


def flanks(grid, lat, step):
    d, lon, yy, h, y, he, _ = section(grid, lat, 55.0, step, 100.0)
    ids, N = ndimage.label(he > 0)
    out = {}
    for n in range(1, N + 1):
        inds = np.flatnonzero(ids == n)
        l = inds[0] == 0
        r = inds[-1] == len(y) - 1
        if (l or r) and len(inds) > 14:
            f = Flank(he[inds], y[inds], l, r, step)
            out[f.side] = f
    return out, (d, lon, yy)


def measured_sections(grids):
    periods = np.geomspace(0.6, 85, 255)
    curve = []
    turns = []
    smallest = []
    for name, grid in grids.items():
        for step in (0.5, 0.25):
            for lat in np.arange(4.2, 5.41, 0.1).round(3):
                fl, _ = flanks(grid, lat, step)
                for side, part in fl.items():
                    base = dict(bathymetry=name, section_lat=lat, side=side, mesh_km=step)
                    series = {1: [], 2: []}
                    for T in periods:
                        for m, v, _ in part.at(T):
                            row = dict(**base, mode=m, **v)
                            series[m].append(row)
                            if step == 0.5:
                                curve.append(row)
                    for m, z in series.items():
                        if not z:
                            continue
                        minima = []

                        def atp(tt):
                            return next(v for mode, v, _ in part.at(tt) if mode == m)

                        for prev, item, nxt in zip(z, z[1:], z[2:]):
                            if not all(r["trapped"] for r in (prev, item, nxt)):
                                continue
                            if item["group_m_s"] < min(prev["group_m_s"], nxt["group_m_s"]):
                                opt = minimize_scalar(
                                    lambda t: atp(t)["group_m_s"],
                                    bounds=(prev["period_min"], nxt["period_min"]),
                                    method="bounded",
                                    options={"xatol": 0.00003},
                                )
                                r = dict(**base, mode=m, kind="interior minimum", **atp(opt.x))
                                turns.append(r)
                                minima.append(r)
                        valid = [r for r in z if r["trapped"]]
                        if valid:
                            lowest = min(valid, key=lambda r: r["group_m_s"])
                            kind = "end of sampled or trapped interval"
                            if minima:
                                turn = min(minima, key=lambda r: r["group_m_s"])
                                if turn["group_m_s"] <= lowest["group_m_s"] + 1e-7:
                                    lowest = turn
                                    kind = "interior minimum"
                            smallest.append(
                                dict(**{k: v for k, v in lowest.items() if k != "kind"}, kind=kind)
                            )
        print("local", name, flush=True)
    writecsv(TAB / "ridge_airy_local_curves.csv", curve)
    writecsv(TAB / "ridge_airy_local_minima.csv", turns)
    writecsv(TAB / "ridge_airy_lowest.csv", smallest)


def path_scan(grids, fine=False):
    x, y, station = port()
    periods = (
        np.arange(11.30, 14.101, 0.025).round(3)
        if fine
        else np.unique(np.r_[np.arange(5, 35.01, 0.25), 11.4, 14.0])
    )
    result = []
    for name, grid in grids.items():
        for dl, step in [(0.05, 0.5), (0.025, 0.5), (0.025, 0.25), (0.0125, 0.5)]:
            lat = np.round(np.arange(3.7, 5.401, dl), 5)
            shape = (len(lat), len(periods), 2)
            vel = np.full(shape, np.nan)
            width = np.full(shape, np.nan)
            esc = np.full((len(periods), 2), np.nan)
            for j, la in enumerate(lat):
                fl, coords = flanks(grid, la, step)
                # An intervening island divides the transverse problem. Follow the eastern outlet towards Talengen.
                part = fl.get("both", fl.get("east"))
                if part is None:
                    continue
                if j == 0:
                    d, xp, yp = coords
                    I = pixel_index(xp, x, 118)
                    J = pixel_index(yp, y, -2)
                    target = np.interp(part.y, d, station[J, I].astype(float), left=65535, right=65535)
                    keep = (target < 65535) & part.core
                for i, T in enumerate(periods):
                    for m, v, weight in part.at(T):
                        if not v["trapped"]:
                            continue
                        vel[j, i, m - 1] = v["group_m_s"]
                        width[j, i, m - 1] = v["effective_cells"]
                        if j == 0 and np.any(keep):
                            esc[i, m - 1] = weighted(target[keep] / 60, weight[keep], np.array([0.5]))[
                                0
                            ]
            ds = distance(axis(lat[1:]), lat[1:], axis(lat[:-1]), lat[:-1])
            inv = 1 / vel
            for source in (5.4, 5.2, 4.8) if fine else (5.4, 5.2, 4.8, 4.7, 4.5):
                end = np.flatnonzero(np.isclose(lat, source, atol=1e-6))[0]
                length = ds[:end]
                for i, T in enumerate(periods):
                    for m in (1, 2):
                        v = vel[: end + 1, i, m - 1]
                        t = length * (inv[1 : end + 1, i, m - 1] + inv[:end, i, m - 1]) / 120
                        ok = np.isfinite(t)
                        guided = sum(t[ok])
                        ex = esc[i, m - 1]
                        w = width[: end + 1, i, m - 1]
                        result.append(
                            dict(
                                bathymetry=name,
                                dlat=dl,
                                mesh_km=step,
                                source_lat=source,
                                mode=m,
                                period_min=T,
                                km=length.sum() / 1000,
                                resolved_km=length[ok].sum() / 1000,
                                missing_sections=" ".join(
                                    f"{a:g}" for a in lat[: end + 1][~np.isfinite(v)]
                                ),
                                least_effective_cells=np.nanmin(w) if np.isfinite(w).any() else np.nan,
                                guided_min=guided if np.all(ok) else np.nan,
                                port_leg_min=ex,
                                arrival_min=guided + ex if np.all(ok) else np.nan,
                            )
                        )
            print("path", name, dl, step, flush=True)
    prefix = "ridge_airy_band" if fine else "ridge_airy_path"
    writecsv(TAB / (prefix + "_delays.csv"), result)
    # The fold of the phase for a varying ridge occurs at stationary travel time at fixed frequency.
    extrema = []
    from collections import defaultdict

    groups = defaultdict(list)
    for r in result:
        groups[tuple(r[k] for k in ("bathymetry", "dlat", "mesh_km", "source_lat", "mode"))].append(r)
    slopes = []
    for tag, z in groups.items():
        for value in ["guided_min", "arrival_min"]:
            if fine:
                band = [r for r in z if 11.4 <= r["period_min"] <= 14.0]
                delta = np.diff([r[value] for r in band]) / np.diff([r["period_min"] for r in band])
                ok = np.isfinite(delta)
                slopes.append(
                    dict(
                        bathymetry=tag[0],
                        dlat=tag[1],
                        mesh_km=tag[2],
                        source_lat=tag[3],
                        mode=tag[4],
                        quantity=value,
                        valid_intervals=int(ok.sum()),
                        total_intervals=len(delta),
                        minimum_slope=np.min(delta[ok]) if ok.any() else np.nan,
                        maximum_slope=np.max(delta[ok]) if ok.any() else np.nan,
                        positive_intervals=int((delta > 0).sum()),
                    )
                )
            for a, b, c in zip(z, z[1:], z[2:]):
                f = np.array([r[value] for r in (a, b, c)])
                T = np.array([r["period_min"] for r in (a, b, c)])
                if not np.isfinite(f).all():
                    continue
                if f[1] > max(f[0], f[2]):
                    kind = "maximum delay"
                elif f[1] < min(f[0], f[2]):
                    kind = "minimum delay"
                else:
                    continue
                q = np.polyfit(T - T[1], f, 2)
                p = T[1] - q[1] / (2 * q[0])
                t = np.polyval(q, p - T[1])
                if not T[0] <= p <= T[2]:
                    p = T[1]
                    t = f[1]
                extrema.append(
                    dict(
                        bathymetry=tag[0],
                        dlat=tag[1],
                        mesh_km=tag[2],
                        source_lat=tag[3],
                        mode=tag[4],
                        quantity=value,
                        kind=kind,
                        period_min=p,
                        delay_min=t,
                    )
                )
    if extrema:
        writecsv(TAB / (prefix + "_extrema.csv"), extrema)
    if fine:
        writecsv(TAB / "ridge_airy_band_slopes.csv", slopes)


def source_minimum_delays(grids):
    local = rows(TAB / "ridge_airy_local_minima.csv")
    x, y, station = port()
    result = []
    for name, grid in grids.items():
        candidates = [
            r
            for r in local
            if r["bathymetry"] == name
            and float(r["section_lat"]) in (4.8, 5.2, 5.4)
            and float(r["mesh_km"]) == 0.25
            and r["side"] in ("both", "east")
        ]
        for dl, step in [(0.025, 0.25), (0.0125, 0.5)]:
            lat = np.round(np.arange(3.7, 5.401, dl), 5)
            paths = [flanks(grid, la, step) for la in lat]
            d, xp, yp = paths[0][1]
            I = pixel_index(xp, x, 118)
            J = pixel_index(yp, y, -2)
            for cand in candidates:
                src = float(cand["section_lat"])
                period = float(cand["period_min"])
                mode = int(cand["mode"])
                use = lat <= src + 1e-8
                la = lat[use]
                speeds = []
                eff = []
                escape = weight_at_wet = np.nan
                for j in range(len(la)):
                    fl = paths[j][0]
                    part = fl.get("both", fl.get("east"))
                    v = None
                    if part is not None:
                        v = next(
                            ((z, w) for m, z, w in part.at(period) if m == mode and z["trapped"]), None
                        )
                    speeds.append(np.nan if v is None else v[0]["group_m_s"])
                    eff.append(np.nan if v is None else v[0]["effective_cells"])
                    if j == 0 and v is not None:
                        target = np.interp(
                            part.y, d, station[J, I].astype(float), left=65535, right=65535
                        )
                        keep = (target < 65535) & part.core
                        if v[1][keep].sum() > 0:
                            escape = weighted(target[keep] / 60, v[1][keep], np.array([0.5]))[0]
                            weight_at_wet = v[1][keep].sum()
                ds = distance(axis(la[:-1]), la[:-1], axis(la[1:]), la[1:])
                v = np.array(speeds)
                t = ds * (1 / v[1:] + 1 / v[:-1]) / 120
                ok = np.isfinite(t)
                guided = t.sum() if ok.all() else np.nan
                result.append(
                    dict(
                        bathymetry=name,
                        dlat=dl,
                        mesh_km=step,
                        source_lat=src,
                        mode=mode,
                        source_min_period_min=period,
                        source_min_group_m_s=cand["group_m_s"],
                        source_effective_cells=cand["effective_cells"],
                        total_km=ds.sum() / 1000,
                        resolved_km=ds[ok].sum() / 1000,
                        missing_sections=" ".join(f"{val:g}" for val in la[~np.isfinite(v)]),
                        path_min_effective_cells=np.nanmin(eff),
                        guided_min=guided,
                        escape_min=escape,
                        escape_contributing_mass=weight_at_wet,
                        arrival_min=guided + escape,
                    )
                )
    writecsv(TAB / "ridge_airy_launch_minima.csv", result)


def parameterization_check(grids):
    checks = []
    for name, grid in grids.items():
        for la in (4.2, 4.7, 4.8, 5.2):
            fl, _ = flanks(grid, la, 0.5)
            part = fl.get("both", fl.get("east"))
            for m, v, _ in part.at(14):
                if not v["trapped"]:
                    continue
                _, native, _ = solve_section(grid, la, waves=[v["wavelength_km"]])
                r = next(p for p in native if p["side"] == part.side and p["order"] == m - 1)
                checks.append(
                    dict(
                        bathymetry=name,
                        latitude=la,
                        mode=m,
                        period_min=14.0,
                        direct_period_min=r["period_min"],
                        group_fixed_frequency=v["group_m_s"],
                        group_fixed_wavenumber=r["group_m_s"],
                    )
                )
    assert max(abs(r["direct_period_min"] - 14) for r in checks) < 1.0e-5
    assert max(abs(r["group_fixed_frequency"] - r["group_fixed_wavenumber"]) for r in checks) < 1.0e-4
    writecsv(TAB / "ridge_airy_parameterization_check.csv", checks)


def main():
    output_folder(TAB)
    x, y, z = globe(GEBCO)
    grids = {"GEBCO": (x, y, -z), "SD02": gmtgrid(BASE / "bathy.SD02.grd")}
    measured_sections(grids)
    parameterization_check(grids)
    path_scan(grids)
    path_scan(grids, True)
    source_minimum_delays(grids)
    slopes = [
        r
        for r in rows(TAB / "ridge_airy_band_slopes.csv")
        if r["mode"] == "1" and r["quantity"] == "arrival_min"
    ]
    assert sum(int(r["valid_intervals"]) for r in slopes) == 2496
    assert max(float(r["maximum_slope"]) for r in slopes) < 0


if __name__ == "__main__":
    main()
