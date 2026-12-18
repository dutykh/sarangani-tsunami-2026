# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Resample the simulations and apply the same filtering and gaps as at the instruments."""

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt

from units import HERE, MINUTE, SNAP, query

WINDOW = {"Talengen": (21, 110), "Davao": (23, 50), "Bitung": (47, 110),
          "Kema": (47, 110), "DART": (85, 110), "Malakal": (95, 150)}


def record_minutes(path, out):
    """Keep just the 360 minutes required by the longest Davao timing comparison."""
    coastal = pd.read_csv(path / "coastal_gauges.csv")
    dart = pd.read_csv(path / "dart_52405.csv")
    records = []
    for station in WINDOW:
        if station == "DART":
            d = dart.copy()
            d["detided_m"] = d.detided_cm / 100.
            measured = d.bridged == "no"
        else:
            d = coastal[coastal.station == station].copy()
            measured = d.status == "measured"
        d["station"] = station
        d["use"] = measured & d.detided_m.notna()
        d["time_min"] = d.minutes
        records.append(d[d.minutes.between(-180, 180)][["station", "time_min", "detided_m", "use"]])
    out.parent.mkdir(exist_ok=True, parents=True)
    pd.concat(records).to_csv(out, index=False, float_format="%.10g")


@lru_cache
def record(station, horizon=150):
    d = pd.read_csv(HERE / "data/clock.csv")
    d = d[d.station == station].set_index("time_min")
    grid = (10 * np.arange(-180, horizon) + 3) / 10.
    a = d.reindex(grid)
    observed = a.detided_m.where(a.use.eq(True)).to_numpy()[180:]
    return grid, a.detided_m.notna().to_numpy(), observed


def mask(station):
    lo, hi = WINDOW[station]
    return (MINUTE >= lo) & (MINUTE <= hi) & np.isfinite(record(station)[2])


@lru_cache
def resample(station):
    """Interpolate 30 s snapshots by a windowed sinc, with cubic end intervals."""
    q = query(station)
    t = SNAP / 30.
    k = q[:, None] / 30. - t
    win = np.sqrt(np.maximum(0., 1. - (k / 10.)**2))
    kernel = np.sinc(k) * np.i0(10. * win) * (np.abs(k) < 10.)
    interior = (q >= 300.) & (q <= SNAP[-1] - 300.)
    kernel[interior] /= kernel[interior].sum(axis=1, keepdims=True)
    spl = CubicSpline(np.r_[0., t], np.vstack([np.zeros((1, len(t))), np.eye(len(t))]))
    kernel[~interior] = spl(np.maximum(0., q[~interior] / 30.))
    return kernel


@lru_cache
def tide(station, horizon=150):
    """Linear map on a clock that starts 18 s after the origin, with 180 min of pre-event rest."""
    t, valid, _ = record(station, horizon)
    x = np.vstack([np.zeros((180, horizon)), np.eye(horizon)])
    if station == "DART":
        def lowpass(a, period):
            return sosfiltfilt(butter(4, 2. / period, output="sos"), a, axis=0)

        padded = np.pad(x, ((180, 180), (0, 0)), mode="reflect")
        u = x - lowpass(padded, 140.)[180:-180]
        ok = ~(((t >= 0.) & (t < 45.)) | ((t >= 81.) & (t <= 86.)))
        u = np.column_stack([np.interp(t, t[ok], col[ok]) for col in u.T])
        y = lowpass(u, 6.)
        y -= y[(t >= 48.) & (t <= 75.)].mean(axis=0)
    else:
        weights = gaussian_filter1d(valid.astype(float), 37, mode="constant")
        total = gaussian_filter1d(valid[:, None] * x, 37, axis=0, mode="constant")
        y = x - np.divide(total, weights[:, None], where=weights[:, None] > .01, out=np.zeros_like(total))
    return y[180:]


if __name__ == "__main__":
    record_minutes(HERE.parent / "observations/data/sea_level", HERE / "results/clock.csv")
