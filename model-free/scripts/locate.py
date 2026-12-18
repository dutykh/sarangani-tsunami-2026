# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Point-source compatibility, shoreline reach, station-by-station isochrons and candidate-source travel times."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARR, R, TAB, distance, np, rows, writecsv
from travel_times import primary, unpack

PICKS = {
    "kiamba": (6.3, "PHIVOLCS first arrival"),
    "maasim": (4.3, "PHIVOLCS first arrival"),
    "kalamansig": (21.3, "PHIVOLCS first arrival"),
    "zamboanga": (54.3, "PHIVOLCS first arrival"),
    "mati": (41.3, "PHIVOLCS first arrival"),
    "tandag": (67.3, "PHIVOLCS first arrival"),
    "davo": (29.0, "Davao ra2 and ras first sustained drawdown"),
    "DART": (88.3167, "NOAA low-pass-subtracted onset of leading positive pulse"),
    "mala": (104.0, "Malakal radar first coherent centimetre packet"),
    "TBSSI": (19.0, "Talengen radar first positive pulse"),
    "bitu": (55.5, "Bitung midpoint of ras and rad onset"),
    "KMMSI": (22.3, "NCEI first arrival; noisy 17-24 min oscillation in Kema radar"),
}
INDO = {"TBSSI", "bitu", "KMMSI"}
SITES = {
    "all": list(PICKS),
    "no_indonesia": [k for k in PICKS if k not in INDO],
    "no_kiamba": [k for k in PICKS if k != "kiamba"],
    "neither": [k for k in PICKS if k not in INDO | {"kiamba"}],
    "philippine_agency": list(PICKS)[:6],
    "no_weak_onsets": [k for k in PICKS if k not in {"KMMSI", "mala"}],
}


def reach(x, y, sites):
    note = []
    for k, (t, why) in PICKS.items():
        s = next(v for v in sites if v["key"] == k)
        T = unpack(ARR / "station_seconds" / f"{k}.npy")
        j, i = np.nonzero(T <= t + 2)
        d = distance(x[i], y[j], float(s["wet_lon"]), float(s["wet_lat"]))
        lo, hi = np.nanmin(y[j]), np.nanmax(y[j])
        jj, ii = np.nonzero(T <= t)
        note.append(
            dict(
                station=k,
                pick_min=t,
                basis=why,
                reach_km_plus2=d.max() / 1000,
                reach_south=lo,
                reach_north=hi,
                north_at_exact=y[jj].max(),
                max_distance_exact_km=distance(
                    x[ii], y[jj], float(s["wet_lon"]), float(s["wet_lat"])
                ).max()
                / 1000,
            )
        )
    writecsv(TAB / "onset_reach.csv", note)


def main():
    x, y, h = primary()
    sites = rows(TAB / "stations_regional.csv")
    reach(x, y, sites)
    iy = np.flatnonzero((y >= 4.35) & (y <= 6.55))
    ix = np.flatnonzero((x >= 123.85) & (x <= 126.35))
    crop = dict(lon=x[ix], lat=y[iy], depth_m=h[np.ix_(iy, ix)])
    sdir = ARR / "station_seconds"
    fields = {k: np.load(sdir / (k + ".npy"), mmap_mode="r") for k in PICKS}
    best = []
    residuals = []
    for name, keys in SITES.items():
        score = np.full(h.shape, np.nan, np.float32)
        for j in range(0, len(y), 192):
            sl = slice(j, j + 192)
            F = np.stack([fields[k][sl] for k in keys])
            valid = (F < 65535).all(axis=0)
            dif = abs(
                F.astype(np.float32) / 60
                - np.array([PICKS[k][0] for k in keys], np.float32)[:, None, None]
            )
            mean = np.maximum(dif - 2, 0).mean(axis=0)
            mean[~valid] = np.nan
            score[sl] = mean
        if name in ("all", "no_indonesia", "no_kiamba", "neither"):
            crop[name] = score[np.ix_(iy, ix)]
        j, i = np.unravel_index(np.nanargmin(score), score.shape)
        jn, ino = np.nonzero(score <= score[j, i] + 1)
        d = distance(x[ino], y[jn], x[i], y[j])
        rr = []
        for k in keys:
            time = float(fields[k][j, i]) / 60
            pk = PICKS[k][0]
            rr.append(time - pk)
            residuals.append(
                dict(selection=name, station=k, observed_min=pk, model_min=time, residual_min=time - pk)
            )
        best.append(
            dict(
                selection=name,
                n=len(keys),
                lon=x[i],
                lat=y[j],
                mean_excess_min=score[j, i],
                n_in_2=sum(abs(v) <= 2 for v in rr),
                median_abs_min=np.median(abs(np.array(rr))),
                near_area_km2=np.sum(np.cos(np.deg2rad(y[jn]))) * (R * np.deg2rad(1 / 240) / 1000) ** 2,
                near_max_distance_km=np.max(d) / 1000,
                near_lon_min=x[ino].min(),
                near_lon_max=x[ino].max(),
                near_lat_min=y[jn].min(),
                near_lat_max=y[jn].max(),
            )
        )
    writecsv(TAB / "point_fit.csv", best)
    writecsv(TAB / "best_residuals.csv", residuals)
    np.savez_compressed(TAB / "timing.npz", **crop)
    print(*best, sep="\n")


if __name__ == "__main__":
    main()
