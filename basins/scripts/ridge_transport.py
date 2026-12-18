# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Sensitivity to near-emergent cross sections, along-axis sampling and the unresolved Sangihe port approach."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    BASE,
    GEBCO,
    TAB,
    distance,
    globe,
    gmtgrid,
    np,
    output_folder,
    pixel_index,
    port,
    writecsv,
)
from ridge_modes import axis, solve_section, at_period, primary_branch


def weighted(v, w, p):
    order = np.argsort(v)
    v, w = v[order], w[order]
    cdf = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(p, cdf, v)


def main():
    output_folder(TAB)
    x, y, z = globe(GEBCO)
    g = x, y, -z
    records = []
    integrals = []
    x, y, stationmap = port()
    waves = np.geomspace(7.0, 420.0, 41)
    for variant, grid, dl in [
        ("GEBCO_0.10deg", g, 0.1),
        ("GEBCO_0.025deg", g, 0.025),
        ("SD02_0.10deg", gmtgrid(BASE / "bathy.SD02.grd"), 0.1),
    ]:
        lats = np.round(np.arange(3.7, 5.4 + 0.001, dl), 4)
        speeds = {T: [] for T in (12, 14, 16)}
        terminal = {}
        for lat in lats:
            geom, r, sh = solve_section(grid, lat, waves=waves)
            periods = at_period(r, [12, 14, 16])
            d, xp, yp, h, wide, angle = geom
            for T in speeds:
                pp = primary_branch(periods, T)
                v = pp["group_m_s"] if pp else np.nan
                speeds[T].append(v)
                records.append(
                    dict(
                        profile=variant,
                        lat=lat,
                        period_min=T,
                        cg_m_s=v,
                        side=pp["side"] if pp else "unresolved",
                    )
                )
                if not np.isclose(lat, 3.7) or not pp:
                    continue
                # Forward approximation for escape from the final guided cross section into the harbor:
                # sample the reverse 15" GEBCO field under the crest-region modal squared elevation.
                cand = [
                    (i, m)
                    for i, m in enumerate(r)
                    if m["side"] == pp["side"] and m["order"] == 0 and m["trapped"]
                ]
                i, _ = min(cand, key=lambda pair: abs(pair[1]["period_min"] - T))
                ph = dict(sh)[i]
                weights = ph[np.flatnonzero(np.abs(wide) <= 55.0001)] ** 2
                I = np.clip(pixel_index(xp, x, 118), 0, len(x) - 1)
                J = np.clip(pixel_index(yp, y, -2), 0, len(y) - 1)
                tv = stationmap[J, I]
                ok = (abs(d) <= 35) & np.isfinite(weights) & (tv < 65535) & (weights > 0)
                if ok.any():
                    terminal[T] = weighted(tv[ok] / 60, weights[ok], np.array([0.1, 0.5, 0.9]))
        for T, vs in speeds.items():
            v = np.array(vs)
            ds = distance(axis(lats[1:]), lats[1:], axis(lats[:-1]), lats[:-1])
            for lo, hi in ((3.7, 5.4), (4.2, 5.3)):
                region = (lats[:-1] >= lo) & (lats[1:] <= hi)
                ok = region & np.isfinite(v[1:] + v[:-1])
                part = np.sum(ds[ok] * (1 / v[1:][ok] + 1 / v[:-1][ok]) / 2) / 60
                tt = terminal.get(T, [np.nan] * 3) if lo == 3.7 else [0.0] * 3
                integrals.append(
                    dict(
                        profile=variant,
                        period_min=T,
                        lat_from=hi,
                        lat_to=lo,
                        total_km=ds[region].sum() / 1000,
                        resolved_km=ds[ok].sum() / 1000,
                        guided_minutes_resolved=part,
                        missing_sections=" ".join(
                            f"{la:.3f}"
                            for la, vv in zip(lats, v)
                            if lo <= la <= hi and not np.isfinite(vv)
                        ),
                        escape_q10_min=tt[0],
                        escape_median_min=tt[1],
                        escape_q90_min=tt[2],
                        hybrid_median_min=part + tt[1] if np.all(ok[region]) else np.nan,
                    )
                )
        print(variant, "complete", flush=True)
    writecsv(TAB / "ridge_transport_sampling.csv", records)
    writecsv(TAB / "ridge_transport_times.csv", integrals)


if __name__ == "__main__":
    main()
