# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Measure raw Davao crests, threshold crossings and filtered waveform errors."""


import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from depths import DATA, RESULTS
from pack_timing import CASES, NESTED, cf
from instruments import record, tide


def raw(t, z):
    """Measure the first packet after removing the level at the end of the ramp."""
    v = z - z[1 if 0 < t[0] < 1 else 0]
    early = np.flatnonzero((t >= 18*60) & (t < 63*60) & (abs(v) >= .02))
    times = np.flatnonzero((t > 29*60) & (t <= 62*60))
    peak = times[np.argmax(v[times])]
    return dict(first_2cm_min=t[early[0]]/60. if len(early) else np.nan,
                crest_min=t[peak]/60., crest_m=v[peak])


def score(t, z, uplift, horizon, stop):
    """Compare on measured minutes only. The error is always evaluated at zero lag."""
    minute = cf.minutes(horizon)
    obs = record("Davao", horizon)[2]
    v = tide("Davao", horizon) @ (np.interp(minute * 60., t, z) - uplift)
    use = (minute >= 23) & (minute <= stop) & np.isfinite(obs)
    lag, best, corr, n = cf.best_offset(obs, v, minute, 23, stop)
    if n != use.sum():
        raise ValueError("Changing the lag removed samples")
    ratio = np.sum((obs[use] - v[use])**2) / np.sum(obs[use]**2)
    return dict(horizon_min=horizon, stop_min=stop, n=n, ratio=ratio,
                correlation=corr, best_correlation=best, delay_min=lag)


def measure(controls=DATA / "controls.npz", others=DATA / "other_runs.npz"):
    rows = []
    with np.load(controls) as outer, np.load(others) as other:
        for key in (*CASES, "double_402", *NESTED, "USGS_v2_402", "COMCOT"):
            d = outer if key in CASES else other
            z = d[key + "_m"]
            dt = float(d[key + "_dt_s"])
            start = 0 if key == "COMCOT" else 1
            t = (np.arange(len(z)) + start) * dt
            row = dict(case=key, dt_s=dt, **raw(t, z))
            if key != "COMCOT":
                row["depth_m"] = float(d[key + "_depth_m"])
            if key in NESTED:
                row.update(score(t, z, float(other[key + "_uplift_m"]), 150, 80))
            elif key not in ("COMCOT", "v2_unit", "USGS_v2_402"):
                row.update(score(t, z, float(other["double_uplift_m"]), 80, 65))
            rows.append(row)
    return pd.DataFrame(rows).set_index("case")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=Path, default=DATA / "controls.npz")
    parser.add_argument("--others", type=Path, default=DATA / "other_runs.npz")
    args = parser.parse_args()
    cf.check_offsets()
    stats = measure(args.controls, args.others)
    RESULTS.mkdir(exist_ok=True)
    stats.to_csv(RESULTS / "timing.csv", float_format="%.12g")
    print(stats[["first_2cm_min", "crest_min", "ratio", "correlation", "delay_min"]].to_string())
