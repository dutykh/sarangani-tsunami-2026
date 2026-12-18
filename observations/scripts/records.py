# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Preserve native timestamps; extract water channels on a UTC minute grid with explicit gaps."""

import gzip
import os
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
RES = Path(os.environ.get("OBS_WORK", ROOT / "work"))
CLEAN = RES / "cleaned"
ORIGIN = pd.Timestamp("2026-06-07 23:37:42")
MID = pd.Timestamp("2026-06-07 23:38:00")
CORE = "TBSSI KMMSI MRTMI AMTSI BETSI bitu davo mala kame imek pele".split()
PERIODS = np.array([12.4206012, 12.0, 23.93447, 25.81934, 6.2103006, 6.0]) * 60


def mad(x):
    v = np.asarray(x)
    v = v[np.isfinite(v)]
    return 1.4826 * np.median(np.abs(v - np.median(v))) if len(v) else np.nan


def components(t, periods=PERIODS):
    phase = 2 * np.pi * np.asarray(t)[:, None] / periods
    return np.column_stack([np.ones(len(t)), np.cos(phase), np.sin(phase)])


def harmonic_fit(t, y, train):
    valid = np.flatnonzero(train & np.isfinite(y))
    valid = valid[:: max(1, len(valid) // 7000)]
    if len(valid) < 60:
        return np.full(len(t), np.nan)
    p = PERIODS if np.ptp(t[valid]) > 6 * 1440 else np.array([12.42, 24, 6.21]) * 60
    X = components(t, p)
    z = y[valid]
    A = X[valid]
    keep = np.ones(len(z), bool)
    for _ in range(4):
        coef = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
        error = z - A @ coef
        scale = max(mad(error), 0.005)
        keep = np.abs(error - np.median(error)) < 4 * scale
    return X @ coef


def consecutive(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return zip(edges[::2], edges[1::2])


def fill_short(y, maxspan):
    finite = np.flatnonzero(np.isfinite(y))
    result = y.copy()
    for a, b in zip(finite[:-1][np.diff(finite) > 1], finite[1:][np.diff(finite) > 1]):
        if b - a <= maxspan:
            result[a + 1 : b] = np.linspace(y[a], y[b], b - a + 1)[1:-1]
    return result


def clean(code, sensor, series, dt, peer=None):
    minute = series.index.round("min")
    raw = series.groupby(minute).median()
    ix = pd.date_range(raw.index.min(), raw.index.max(), freq="min")
    y = raw.reindex(ix).to_numpy(dtype=float)
    t = (ix - ORIGIN).total_seconds().to_numpy() / 60
    # Reject isolated one-sample spikes only when both neighbours agree and the departure is exceptional.
    dy = np.diff(y)
    typical = max(mad(dy), 0.001)
    spike = np.zeros(len(y), bool)
    if len(y) > 2:
        spike[1:-1] = (np.abs(y[1:-1] - (y[:-2] + y[2:]) / 2) > max(12 * typical, 0.12)) & (
            np.abs(y[2:] - y[:-2]) < max(4 * typical, 0.035)
        )
    if peer is not None:
        aligned = peer.groupby(peer.index.round("min")).median().reindex(ix).to_numpy()
        delta = y - aligned
        paired_bad = np.abs(delta - np.nanmedian(delta)) > 0.45
    else:
        paired_bad = np.zeros(len(y), bool)
    clean_y = y.copy()
    clean_y[spike | paired_bad] = np.nan
    fit = harmonic_fit(t, clean_y, (t < 0) | (t > 1440))
    # Interpolate only between close measured samples. Slow local departure from the harmonic fit is removed by a symmetric, normalized Gaussian average.
    inter = fill_short(clean_y, min(max(3, round(1.5 * dt)), 15))
    difference = inter - fit
    ok = np.isfinite(difference)
    centered = np.where(ok, difference, 0.0)
    den = ndimage.gaussian_filter1d(ok.astype(float), 37, mode="constant")
    smooth = np.divide(
        ndimage.gaussian_filter1d(centered, 37, mode="constant"),
        den,
        out=np.full(len(den), np.nan),
        where=den > 0.32,
    )
    tide = fit + smooth
    residual = inter - tide
    return pd.DataFrame(
        {
            "utc": ix,
            "minute": t,
            "feature_minute": t + {"bitu_rad": -3.1, "mala_ra2": -0.9}.get(code + "_" + sensor, 0.0),
            "raw_m": y,
            "interpolated": (~np.isfinite(clean_y)) & np.isfinite(inter),
            "spike": spike,
            "peer_outlier": paired_bad,
            "harmonic_m": fit,
            "tide_m": tide,
            "residual_m": residual,
        }
    )


def channel_type(sn):
    if sn in ("prt", "prte"):
        return "bottom pressure, mixed cadence"
    if sn in (
        "rad",
        "ra1",
        "ra2",
        "ra3",
        "ras",
        "prs",
        "prs1",
        "prs2",
        "pr2",
        "pr3",
        "enc",
        "enc2",
        "flt",
        "flo",
        "bub",
        "bwl",
        "wl",
        "wls",
        "pwl",
        "pw",
        "pr1",
        "se1",
        "se2",
        "main",
        "aux",
        "rad1",
        "rad2",
        "level",
        "aqu",
        "noaa1",
    ):
        return "sea level"
    return "auxiliary or unverified units"


def getraw(code):
    parts = sorted((ROOT / "data/ioc").glob(code + "_??_??.json.gz"))
    allrows = []
    for p in parts:
        with gzip.open(p) as f:
            rows = json.load(f)
        if isinstance(rows, list):
            allrows.extend(rows)
    if not allrows:
        return pd.DataFrame(columns=["stime", "sensor", "slevel"]), len(parts)
    frame = pd.DataFrame(allrows)[["stime", "sensor", "slevel"]]
    frame["stime"] = pd.to_datetime(frame.stime, format="mixed")
    frame["slevel"] = pd.to_numeric(frame.slevel, errors="coerce")
    return frame.drop_duplicates(), len(parts)


def main():
    CLEAN.mkdir(parents=True, exist_ok=True)
    stations = pd.read_csv(RES / "stations.csv")
    rows = []
    comp = []
    status = []
    targets = set(sys.argv[1:])
    for st in stations.itertuples():
        if targets and st.code not in targets:
            continue
        frame, nfiles = getraw(st.code)
        status.append(
            dict(
                code=st.code,
                n_windows=nfiles,
                n_rows=len(frame),
                channels=" ".join(sorted(frame.sensor.unique())),
            )
        )
        if len(frame):
            native = RES / "native"
            native.mkdir(exist_ok=True)
            frame.sort_values(["stime", "sensor"]).to_csv(
                native / (st.code + ".csv.gz"),
                index=False,
                compression={"method": "gzip", "compresslevel": 3},
                float_format="%.8g",
            )
        if st.code == "pagb" and (ROOT / "data/noaa/pago_minute.json").exists():
            noaa = pd.DataFrame(json.loads((ROOT / "data/noaa/pago_minute.json").read_text())["data"])
            noaa = pd.DataFrame(
                {
                    "stime": pd.to_datetime(noaa.t),
                    "sensor": "noaa1",
                    "slevel": pd.to_numeric(noaa.v, errors="coerce"),
                }
            )
            frame = pd.concat([frame, noaa], ignore_index=True)
        for sn, g in frame.groupby("sensor"):
            ss = g.groupby("stime").slevel.median().sort_index().dropna()
            dt = (
                np.median(np.diff(ss.index.to_numpy()) / np.timedelta64(1, "m"))
                if len(ss) > 1
                else np.nan
            )
            kind = channel_type(sn)
            span = ss.quantile(0.95) - ss.quantile(0.05)
            desc = dict(
                code=st.code,
                sensor=sn,
                provider="NOAA CO-OPS" if sn == "noaa1" else "IOC",
                kind=kind,
                samples=len(ss),
                dt_min=dt,
                first_utc=ss.index.min(),
                last_utc=ss.index.max(),
                p95_minus_p05=span,
            )
            other = ROOT / "data/comparison" / f"{st.code}_{sn}_raw.csv"
            if other.is_file():
                a = pd.read_csv(other)
                ts = (
                    pd.Timestamp("2026-06-07 23:37:41")
                    + pd.to_timedelta(a.min_after_origin, unit="min")
                ).dt.round("s")
                v = ss.reindex(ts).to_numpy()
                valid = np.isfinite(v)
                comp.append(
                    dict(
                        code=st.code,
                        sensor=sn,
                        provided=len(a),
                        matched=valid.sum(),
                        max_difference_m=np.max(np.abs(v[valid] - a.sea_level_m[valid]))
                        if valid.any()
                        else np.nan,
                    )
                )
            if kind == "sea level" and len(ss) > 70 and 0.05 < dt <= 15 and span > 0.006:
                good = ss[np.abs(ss - ss.median()) < 15]
                peer = (
                    frame[frame.sensor == "ra2"].set_index("stime").slevel
                    if st.code == "davo" and sn in ("rad", "ras")
                    else None
                )
                if st.code == "lega" and sn == "ra2":
                    peer = frame[frame.sensor == "rad"].set_index("stime").slevel
                d = clean(st.code, sn, good, dt, peer) if len(good) > 70 else None
                if d is not None:
                    bg = d.residual_m[(d.minute < 0) & (d.minute >= -6 * 1440)]
                    e = d[(d.minute > 0) & (d.minute < 720)]
                    desc.update(
                        noise_m=mad(bg),
                        event_coverage=e.raw_m.notna().sum() / 720,
                        max_abs_12h_m=e.residual_m.abs().max(),
                        bg_p99_m=bg.abs().quantile(0.99),
                    )
                    d.to_csv(
                        CLEAN / f"{st.code}_{sn}.csv.gz",
                        index=False,
                        float_format="%.5f",
                        compression={"method": "gzip", "compresslevel": 3},
                    )
            rows.append(desc)
    for name, r in [
        ("sensor_inventory", rows),
        ("station_coverage", status),
        ("supplied_comparison", comp),
    ]:
        pd.DataFrame(r).to_csv(RES / (name + ".csv"), index=False, float_format="%.7g")


if __name__ == "__main__":
    main()
