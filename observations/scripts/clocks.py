# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Positive lag means that the second trace shows the same feature later on its published clock."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from records import CLEAN, RES, ROOT, ORIGIN, components
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize_scalar

pairs = [
    ("bitu_ras", "bitu_rad"),
    ("davo_ra2", "davo_ras"),
    ("davo_ra2", "davo_rad"),
    ("mala_ra3", "mala_rad"),
    ("mala_ra3", "mala_ra2"),
    ("mala_ra3", "mala_prs"),
    ("KMMSI_rad", "bitu_ras"),
    ("KMMSI_rad", "bitu_rad"),
]


def mintrace(key):
    return pd.read_csv(CLEAN / (key + ".csv.gz")).set_index("minute")


def xcorr(x, y, a, b, limit=9, band=False):
    t = x.index.to_numpy()
    u = y.index.to_numpy()
    keep = (t >= a) & (t < b)
    t = t[keep]
    v = x.to_numpy()[keep]
    w = y.to_numpy()
    if band:

        def sm(arr):
            mask = np.isfinite(arr)
            den = gaussian_filter1d(mask.astype(float), 1.5)
            return np.where(
                mask & (den > 0.55),
                gaussian_filter1d(np.where(mask, arr, 0), 1.5) / np.maximum(den, 0.001),
                np.nan,
            )

        v = sm(v)
        w = sm(w)

    def score(lag):
        z = np.interp(t + lag, u, w, left=np.nan, right=np.nan)
        ok = np.isfinite(v) & np.isfinite(z)
        if ok.sum() < max(15, len(t) * 0.45):
            return -1.0
        return np.corrcoef(v[ok], z[ok])[0, 1]

    grid = np.arange(-limit, limit + 0.1, 0.5)
    scores = np.array([score(g) for g in grid])
    usable = np.isfinite(scores) & (scores > -1)
    if not usable.any():
        return np.nan, np.nan
    best = grid[np.argmax(np.where(usable, scores, -np.inf))]
    res = minimize_scalar(
        lambda h: -score(h),
        bounds=(max(-limit, best - 0.5), min(limit, best + 0.5)),
        method="bounded",
    )
    return res.x, -res.fun


def phase_lag(x, y):
    z = pd.concat([x, y], axis=1, join="inner").dropna()
    z = z[~((z.index >= 0) & (z.index < 1440))]
    z = z[(z.index >= -7 * 1440) & (z.index < 5 * 1440)]
    if len(z) < 60:
        return np.nan
    X = components(z.index, np.array([745.236, 1436.07, 372.6]))
    c = np.linalg.lstsq(X, z, rcond=None)[0]
    ph = np.arctan2(c[4], c[1])
    return np.angle(np.exp(1j * (ph[1] - ph[0]))) * 745.236 / (2 * np.pi)


def prediction(key):
    data = pd.read_csv(ROOT / "data/turning_points.csv", parse_dates=["local_time"])
    return data[data.site == key]


def external_extrema(key):
    data = prediction(key)
    return list(data[["local_time", "height_m", "is_high"]].itertuples(index=False, name=None))


def main():
    rows = []
    for k, j in pairs:
        x = mintrace(k)
        y = mintrace(j)
        t = x.index
        for a, b, window in [
            (45, 230, "event"),
            (50, 105, "early"),
            (105, 180, "middle"),
            (180, 300, "late"),
        ] + [(d * 1440, (d + 1) * 1440, "background") for d in [-6, -5, -4, -3, -2, -1, 1, 2, 3]]:
            for smooth in [True, False] if k.startswith("KMMSI") else [False]:
                lag, r = xcorr(x.residual_m, y.residual_m, a, b, band=smooth)
                rows.append(
                    dict(
                        reference=k,
                        second=j,
                        window=window,
                        start_min=a,
                        end_min=b,
                        smoothed=smooth,
                        lag_min=lag,
                        correlation=r,
                    )
                )
        rows.append(
            dict(
                reference=k,
                second=j,
                window="semidiurnal common epochs",
                lag_min=phase_lag(x.raw_m, y.raw_m),
            )
        )
    pd.DataFrame(rows).to_csv(RES / "clocks.csv", index=False, float_format="%.4f")
    out = []
    for name, key in [
        ("bitung", "bitu_rad"),
        ("bitung", "bitu_ras"),
        ("davao", "davo_ra2"),
        ("malakal", "mala_ra3"),
    ]:
        offset = 9 if name == "malakal" else 8
        d = mintrace(key)
        t = d.index.to_numpy()
        obs = d.raw_m.to_numpy()
        for local, height, high in external_extrema(name):
            m = (local - pd.Timedelta(hours=offset) - ORIGIN).total_seconds() / 60
            if not -6.96 * 1440 < m < 4.9 * 1440 or 0 < m < 1440:
                continue
            w = (abs(t - m) <= 80) & np.isfinite(obs)
            if w.sum() < 65:
                continue
            p = np.polyfit(t[w] - m, obs[w], 2)
            dt = -p[1] / (2 * p[0])
            if abs(dt) < 70 and ((p[0] < 0) == high):
                out.append(
                    dict(
                        sensor=key,
                        predicted_local=local,
                        predicted_height_m=height,
                        high=high,
                        observed_minus_predicted_min=dt,
                    )
                )
    pd.DataFrame(out).to_csv(
        RES / "predicted_tidal_extrema_clocks.csv", index=False, float_format="%.4f"
    )


if __name__ == "__main__":
    main()
