# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Relative timing, rejected readings and common pressure samples in the two archives."""

import pandas as pd
import numpy as np
from clocks import mintrace, xcorr
from records import RES, ROOT
from dart import read


def save(name, rows):
    frame = pd.DataFrame(rows)
    frame.to_csv(RES / (name + ".csv"), index=False, float_format="%.7g")
    print(frame.to_string(index=False))


def main():
    radar = mintrace("bitu_rad").residual_m
    ref = mintrace("bitu_ras").residual_m
    tests = []
    for a, b in [(45, 230), (50, 105), (30, 240), (60, 300)]:
        lag, r = xcorr(ref, radar, a, b)
        tests.append(
            dict(series="IOC", start_min=a, end_min=b, lag_rad_minus_ras_min=lag, correlation=r)
        )
    # A second reduction uses one-minute residuals on an integer time axis. Sample the lag every 3 seconds.
    path = ROOT / "data/comparison"
    x, y = [pd.read_csv(path / f"bitu_{s}_detided.csv", index_col=0).residual_m for s in ("ras", "rad")]
    for a, b in [(30, 240), (40, 180), (60, 300)]:
        segment = x[(x.index >= a) & (x.index < b)]
        lags = np.arange(-180, 181) / 20
        corr = [np.corrcoef(segment, np.interp(segment.index + lag, y.index, y))[0, 1] for lag in lags]
        i = np.argmax(corr)
        tests.append(
            dict(
                series="comparison",
                start_min=a,
                end_min=b,
                lag_rad_minus_ras_min=lags[i],
                correlation=corr[i],
            )
        )
    save("bitung_lags", tests)
    tests = []
    for station, channels, window in [
        ("davo", ["rad", "ra2", "ras"], [128.3, 129.3]),
        ("mala", ["prs", "rad", "ra2", "ra3"], [114.3, 115.3, 116.3]),
    ]:
        for channel in channels:
            key = station + "_" + channel
            for t, r in mintrace(key).loc[window].iterrows():
                tests.append(
                    dict(
                        channel=key,
                        minute=t,
                        raw_m=r.raw_m,
                        raw_minus_tide_m=r.raw_m - r.tide_m,
                        spike=r.spike,
                        peer_outlier=r.peer_outlier,
                    )
                )
    save("sensor_glitches", tests)
    tests = []
    for station, filename, codes in [
        ("52405", "june", ["dgum", "dgum2"]),
        ("21420", "21420", ["dryu", "dryu2"]),
    ]:
        n = read(ROOT / f"data/ndbc/{filename}.txt")
        n = n[(n.typ == 2) & (n.utc.dt.second == 0) & (n.m < 9000)]
        for code in codes:
            d = pd.read_csv(RES / f"native/{code}.csv.gz", parse_dates=["stime"])
            for sn, part in d.groupby("sensor"):
                joint = n.merge(part, left_on="utc", right_on="stime")
                tests.append(
                    dict(
                        station=station,
                        code=code,
                        sensor=sn,
                        ndbc_valid_min=len(n),
                        common_min=len(joint),
                        identical_min=int((joint.m == joint.slevel).sum()),
                        max_abs_difference_m=abs(joint.m - joint.slevel).max(),
                    )
                )
    save("pressure_overlap", tests)


if __name__ == "__main__":
    main()
