# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""PGEN offsets from daily NGL solutions over several calendar windows."""

from records import ROOT, RES
import numpy as np
import pandas as pd


def ngl():
    d = pd.read_csv(ROOT / "data/field/PGEN.tenv3", sep=r"\s+")
    day = pd.to_datetime(d.iloc[:, 1], format="%y%b%d")
    t = (day - pd.Timestamp("2026-06-08")).dt.days.values
    enu = np.c_[
        d["_e0(m)"] + d["__east(m)"], d["____n0(m)"] + d["_north(m)"], d["u0(m)"] + d["____up(m)"]
    ]
    out = []
    for pre, post in [(365, 3), (180, 3), (60, 3), (365, 7), (365, 30)]:
        use = (t >= -pre) & (t < 0)
        after = (t >= 0) & (t < post)
        slope, intercept = np.polyfit(t[use], enu[use], 1)
        residual = enu - (t[:, None] * slope + intercept)
        step = residual[after].mean(axis=0)
        for k, c in enumerate("ENU"):
            out.append(
                dict(
                    component=c,
                    pre_window_days=pre,
                    post_window_days=post,
                    pre_epochs=sum(use),
                    post_epochs=sum(after),
                    offset_m=step[k],
                    pre_rms_m=np.sqrt(np.mean(residual[use, k] ** 2)),
                    post_sd_m=residual[after, k].std(ddof=1),
                )
            )
    pd.DataFrame(out).to_csv(RES / "pgen_windows.csv", index=False, float_format="%.10g")
    print(pd.DataFrame(out).head(3).to_string(index=False))

    # Keep the first full post-event UTC day separate from the preceding trend.
    # Shifting the split one day tests the sensitivity to including 8 June in the fit.
    sensitivity = []
    for split in [0, 1]:
        active = (t >= split - 365) & (t < split)
        slope, intercept = np.polyfit(t[active], enu[active], 1)
        residual = 1000 * (enu - (t[:, None] * slope + intercept))
        for start, end in [(split, split + 3), (120, 150)]:
            sample = (t >= start) & (t < end)
            for k, c in enumerate("ENU"):
                sensitivity.append(
                    dict(
                        component=c,
                        last_fit_day=day[active].max().date(),
                        fit_epochs=active.sum(),
                        first_mean_day=day[sample].min().date(),
                        last_mean_day=day[sample].max().date(),
                        mean_epochs=sample.sum(),
                        offset_mm=residual[sample, k].mean(),
                        fit_rms_mm=np.sqrt(np.mean(residual[active, k] ** 2)),
                        mean_window_sd_mm=residual[sample, k].std(ddof=1),
                    )
                )
    frame = pd.DataFrame(sensitivity)
    frame.to_csv(RES / "pgen_dates.csv", index=False, float_format="%.10g")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    ngl()
