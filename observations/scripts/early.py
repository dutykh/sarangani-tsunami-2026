# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Test the simultaneous early excursion against the same procedure at quiet pseudo-origins."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from records import RES, CLEAN
import numpy as np
import pandas as pd

KEYS = [
    "TBSSI_rad",
    "KMMSI_rad",
    "bitu_ras",
    "bitu_rad",
    "MRTMI_rad",
    "davo_ra2",
    "mala_ra3",
    "kame_rad",
    "imek_rad",
]


def one(t, y, offset):
    u = t - offset
    train = (u >= -90) & (u <= 12) & np.isfinite(y)
    if train.sum() < 72:
        return None
    poly = np.polyfit(u[train], y[train], 2)
    take = (u >= 8) & (u < 42)
    v = (y[take] - np.polyval(poly, u[take])) * 100
    time = u[take]

    def exc(a, b, sign):
        k = np.flatnonzero((time >= a) & (time < b) & np.isfinite(v))
        if len(k) < 2:
            return np.nan, np.nan
        i = k[np.argmax(sign * v[k])]
        return time[i], v[i]

    tp, p = exc(17, 21, 1)
    tn, n = exc(20, 26, -1)
    tl, l = exc(30, 37, 1)
    return (
        {
            "early_crest_min": tp,
            "early_crest_cm": p,
            "next_trough_min": tn,
            "next_trough_cm": n,
            "crest30_37_min": tl,
            "crest30_37_cm": l,
            "drop_cm": p - n,
        },
        time,
        v,
    )


def main():
    epochs = list(range(-6 * 1440 + 120, -120, 30)) + [0]
    records, series = [], []
    for key in KEYS:
        path = CLEAN / (key + ".csv.gz")
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        t, y = (
            frame.minute.to_numpy(),
            frame.raw_m.where(~frame.spike & ~frame.peer_outlier).to_numpy(),
        )
        for epoch in epochs:
            i, j = np.searchsorted(t, [epoch - 91, epoch + 42])
            result = one(t[i:j], y[i:j], epoch)
            if result is None:
                continue
            metrics, u, v = result
            records.append(dict(channel=key, pseudo_origin_min=epoch, **metrics))
            if epoch == 0:
                series.extend(dict(channel=key, minute=x, residual_cm=z) for x, z in zip(u, v))
    df = pd.DataFrame(records)
    df.to_csv(RES / "early_controls.csv", index=False, float_format="%.4f")
    series = pd.DataFrame(series)
    series.to_csv(RES / "early_traces.csv", index=False, float_format="%.4f")
    out = []
    for key, g in df.groupby("channel", sort=False):
        event = g[g.pseudo_origin_min == 0]
        if event.empty:
            continue
        row = event.iloc[0].to_dict()
        bg = g[g.pseudo_origin_min < 0]
        for feat in ["early_crest_cm", "drop_cm"]:
            v = bg[feat].dropna()
            row[feat + "_bg_abs95"] = v.abs().quantile(0.95)
            row[feat + "_bg_exceedances"] = sum(v >= row[feat])
            row[feat + "_bg_n"] = len(v)
        out.append(row)
    pd.DataFrame(out).to_csv(RES / "early_summary.csv", index=False, float_format="%.4f")
    w = df.pivot(index="pseudo_origin_min", columns="channel", values="drop_cm")
    keys = ["TBSSI_rad", "KMMSI_rad", "bitu_ras"]
    w = w[keys].dropna()
    e = w.loc[0]
    bg = w.loc[w.index < 0]
    print(
        "Contemporaneous full-window controls, exceedances at all three:",
        len(bg),
        (bg >= e).all(axis=1).sum(),
    )
    print(pd.DataFrame(out).round(2).to_string(index=False))
    print(
        series[(series.minute > 15) & (series.minute < 36)]
        .pivot(index="minute", columns="channel", values="residual_cm")
        .round(1)
        .to_string()
    )


if __name__ == "__main__":
    main()
