# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Tidal state at the earthquake and survey dates. All output local times are Philippine time."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clocks import external_extrema, prediction
from records import CLEAN, RES, ORIGIN

LOCAL = pd.Timedelta(hours=8)
SURVEY = pd.date_range("2026-06-09", "2026-06-20", inclusive="left", freq="min")
EVENT = ORIGIN + LOCAL
SITES = [
    "glan",
    "general-santos",
    "sarangani",
    "jose-abad-santos",
    "kiamba",
    "maasim",
    "davao",
]


def xtime(index):
    return np.asarray((pd.DatetimeIndex(index) - EVENT).total_seconds() / 60)


def summary(site, method, datum, event, levels):
    z = levels.dropna()
    return dict(
        site=site,
        method=method,
        datum=datum,
        event_m=event,
        survey_min_m=z.min(),
        survey_max_m=z.max(),
        low_local=z.idxmin(),
        high_local=z.idxmax(),
        bias_min_m=event - z.max(),
        bias_max_m=event - z.min(),
        arbitrary_phase_span_m=z.max() - z.min(),
    )


def main():
    summaries, days, series, events, extrema_rows = [], [], [], [], []
    for site in SITES:
        row = prediction(site).iloc[0]
        datum = row.datum
        method = row.method
        ex = external_extrema(site)
        times = pd.DatetimeIndex([a for a, _, _ in ex])
        heights = np.array([h for _, h, _ in ex])
        x = xtime(times)
        idx = np.argsort(x)
        x, heights = x[idx], heights[idx]
        for lt, h, high in ex:
            extrema_rows.append(dict(site=site, local_time=lt, datum=datum, height_m=h, is_high=high))

        def halfcos(u):
            left = np.searchsorted(x, u, side="right") - 1
            frac = (u - x[left]) / (x[left + 1] - x[left])
            w = 0.5 * (1 - np.cos(np.pi * frac))
            return heights[left] * (1 - w) + heights[left + 1] * w

        i = np.searchsorted(x, 0)
        event = float(halfcos(0))
        alternative = float(PchipInterpolator(x, heights)(0))
        levels = pd.Series(halfcos(xtime(SURVEY)), index=SURVEY)
        rec = summary(site, method, datum, event, levels)
        rec.update(
            previous_extremum_local=EVENT + pd.Timedelta(minutes=x[i - 1]),
            previous_extremum_m=heights[i - 1],
            next_extremum_local=EVENT + pd.Timedelta(minutes=x[i]),
            next_extremum_m=heights[i],
            event_pchip_m=alternative,
            event_rising=heights[i] > heights[i - 1],
        )
        summaries.append(rec)
        series.append(
            pd.DataFrame(
                dict(
                    site=site,
                    method=method,
                    datum=datum,
                    local_time=SURVEY[::60],
                    level_m=levels.iloc[::60].values,
                )
            )
        )
        for date, g in levels.groupby(levels.index.normalize()):
            r = summary(site, method, datum, event, g)
            r["date_local"] = date
            days.append(r)
    for site, key in [("Davao", "davo_ra2"), ("Talengen", "TBSSI_rad")]:
        d = pd.read_csv(CLEAN / (key + ".csv.gz"), parse_dates=["utc"])
        d = d.set_index(d.utc + LOCAL)
        ref = (d.index >= pd.Timestamp("2026-06-01 08:00")) & (d.index < pd.Timestamp("2026-06-20"))
        center = d.loc[ref, "harmonic_m"].mean()
        t = np.asarray((d.index - EVENT).total_seconds() / 60)
        obs = d.raw_m.where(~d.spike & ~d.peer_outlier)
        valid0 = (abs(t) < 4) & obs.notna()
        idx = np.flatnonzero(valid0)
        j = idx[np.argmin(abs(t[idx]))]
        mid = np.argmin(abs(t))
        raw = obs.iloc[j]
        fit0 = np.interp(0, t[mid - 1 : mid + 2], d.tide_m.iloc[mid - 1 : mid + 2])
        harm0 = np.interp(0, t[mid - 1 : mid + 2], d.harmonic_m.iloc[mid - 1 : mid + 2])
        pre = ref & (t < 0) & obs.notna()
        post = ref & (t > 1440) & obs.notna()
        diff = (d.tide_m - d.harmonic_m).abs()
        datum = "station reference, centred on 1–19 June fitted mean"
        observed = d.tide_m.where(obs.notna()).reindex(SURVEY) - center
        harm = d.harmonic_m.reindex(SURVEY) - center
        events.append(
            dict(
                site=site,
                sensor=key,
                raw_utc=d.utc.iloc[j],
                raw_m=raw,
                raw_minute=t[j],
                local_tide_at_origin_m=fit0,
                harmonic_at_origin_m=harm0,
                centering_mean_m=center,
                local_tide_origin_centered_m=fit0 - center,
                raw_origin_centered_m=raw - center,
                pre_abs_local_minus_harmonic_p95_m=diff[pre].quantile(0.95),
                post_abs_local_minus_harmonic_p95_m=diff[post].quantile(0.95),
            )
        )
        for method, lev, event in [
            ("observed smooth tide at native samples", observed, fit0 - center),
            ("station harmonic tide", harm, harm0 - center),
        ]:
            summaries.append(summary(site, method, datum, event, lev))
            series.append(
                pd.DataFrame(
                    dict(
                        site=site,
                        method=method,
                        datum=datum,
                        local_time=SURVEY[::60],
                        level_m=lev.iloc[::60].values,
                    )
                )
            )
            for date, g in lev.groupby(lev.index.normalize()):
                r = summary(site, method, datum, event, g)
                r["date_local"] = date
                r["fraction_of_minutes"] = g.notna().mean()
                days.append(r)
    # Compare both Davao series at the same minutes after removing their independent vertical datums.
    df = pd.concat(series, ignore_index=True)
    wide = (
        df[df.site.str.lower() == "davao"]
        .pivot(index="local_time", columns="method", values="level_m")
        .dropna()
    )
    a = wide["published station extrema"]
    b = wide["observed smooth tide at native samples"]
    diff = b - a
    bias = diff.median()
    print(
        "Davao hourly prediction against observed tide, shared epochs, fitted datum offset, centered RMSE / p95 abs:",
        len(diff),
        bias,
        np.sqrt(np.mean((diff - bias) ** 2)),
        abs(diff - bias).quantile(0.95),
    )
    for name, tbl in [
        ("tide_summary", pd.DataFrame(summaries)),
        ("tide_daily", pd.DataFrame(days)),
        ("tide_hourly", df),
        ("tide_gauge_event", pd.DataFrame(events)),
        ("tide_prediction_extrema", pd.DataFrame(extrema_rows)),
    ]:
        tbl.to_csv(RES / (name + ".csv"), index=False, float_format="%.5f")
    print(
        pd.DataFrame(summaries)[
            [
                "site",
                "method",
                "event_m",
                "survey_min_m",
                "survey_max_m",
                "bias_min_m",
                "bias_max_m",
                "event_pchip_m",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(pd.DataFrame(events).to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
