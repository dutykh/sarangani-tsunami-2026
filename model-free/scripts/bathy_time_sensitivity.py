# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Repeat source-region travel times and gauge placement using the embedded SD02 grid."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    ARR,
    BASE,
    HUMPS,
    RIDGE_POINTS,
    TAB,
    gmtgrid,
    interp,
    np,
    oceanmask,
    snap,
    station_list,
    writecsv,
)
from travel_times import primary, marcher
from locate import PICKS, SITES


def run():
    x, y, base = primary()
    solver = marcher()
    sta = station_list()
    xi = (x >= 123.85) & (x <= 126.35)
    yi = (y >= 3.45) & (y <= 6.60)
    xx = x[xi]
    yy = y[yi]
    rec = []
    positions = []
    picktimes = []
    bathy2 = gmtgrid(BASE / "bathy.SD02.grd")
    u, v, _ = bathy2
    i = (x >= u[0]) & (x <= u[-1])
    j = (y >= v[0]) & (y <= v[-1])
    for label in ("GEBCO", "SD02_embedded"):
        h = base.copy()
        if label == "SD02_embedded":
            h[np.ix_(j, i)] = interp(bathy2, x[i][None, :], y[j][:, None])
        mask = oceanmask(h)
        alltime = {}
        for key, (pick, _) in PICKS.items():
            _, lon, lat, *_ = sta[key]
            j0, i0, dist = snap((x, y, h), mask, lon, lat, (5, 15) if key == "davo" else None)
            if label == "GEBCO":
                raw = np.load(ARR / "station_seconds" / (key + ".npy"), mmap_mode="r")
                field = raw[np.ix_(yi, xi)].astype(np.float32)
                field[field == 65535] = np.nan
                field /= 60
            else:
                raw = solver(h, y[0], 1 / 240, [j0 * len(x) + i0])
                vraw = raw[np.ix_(yi, xi)]
                field = vraw / 60
                field[~np.isfinite(field)] = np.nan
            alltime[key] = field
            positions.append(
                dict(
                    bathymetry=label,
                    station=key,
                    lon=x[i0],
                    lat=y[j0],
                    offset_km=dist,
                    depth_m=h[j0, i0],
                )
            )
            for src, (lon0, lat0) in (HUMPS | RIDGE_POINTS).items():
                j1, i1, _ = snap((x, y, h), mask, lon0, lat0)
                inreg = (xx[0] <= x[i1] <= xx[-1]) and yy[0] <= y[j1] <= yy[-1]
                value = (
                    field[np.argmin(abs(yy - y[j1])), np.argmin(abs(xx - x[i1]))] if inreg else np.nan
                )
                picktimes.append(dict(bathymetry=label, source=src, station=key, reverse_min=value))
        for name, keys in SITES.items():
            a = np.stack([alltime[k] for k in keys])
            expected = np.array([PICKS[k][0] for k in keys])[:, None, None]
            score = np.mean(np.maximum(abs(a - expected) - 2, 0), axis=0)
            j0, i0 = np.unravel_index(np.nanargmin(score), score.shape)
            rec.append(
                dict(
                    bathymetry=label,
                    selection=name,
                    lon=xx[i0],
                    lat=yy[j0],
                    mean_excess_min=score[j0, i0],
                )
            )

        print(label, rec[-len(SITES)], flush=True)
    writecsv(TAB / "point_fit_bathymetry.csv", rec)
    writecsv(TAB / "gauge_bathymetry.csv", positions)
    writecsv(TAB / "point_times_bathymetry.csv", picktimes)


if __name__ == "__main__":
    run()
