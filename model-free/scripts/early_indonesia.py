# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Early Indonesian pulses on native timestamps, local pre-event controls, and alternative onset bounds."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARR, OBS, TAB, np, writecsv
from locate import PICKS
from travel_times import primary

FILES = (
    "TBSSI_rad",
    "KMMSI_rad",
    "bitu_ras",
    "bitu_rad",
    "MRTMI_rad",
    "AMTSI_rad",
    "davo_ras",
    "davo_ra2",
    "mala_rad",
    "mala_ra2",
)


def analyse():
    paths = {}
    summary = []
    ser = []
    for name in FILES:
        t, z = np.loadtxt(OBS / (name + "_raw.csv"), delimiter=",", skiprows=1).T
        ok = np.isfinite(z + t)
        t = t[ok]
        z = z[ok]
        for interval in [(-90, 12), (-110, 0), (-70, 10)]:
            a, b = interval
            fit = (t >= a) & (t <= b)
            poly = np.polynomial.Polynomial.fit(t[fit], z[fit], 2)
            v = (z - poly(t)) * 100

            def take(c, d):
                q = (t >= c) & (t < d)
                return t[q], v[q]

            def ave(c, d):
                _, w = take(c, d)
                return np.mean(w) if w.size else np.nan

            # A common positive step is distinct from a positive height above an extrapolated quadratic.
            def jump(c):
                return ave(c, c + 3) - ave(c - 4, c - 1)

            control = np.array(
                [
                    jump(j)
                    for j in range(-85, -5)
                    if len(take(j, j + 3)[0]) == 3 and len(take(j - 4, j - 1)[0]) == 3
                ]
            )
            if not len(control):
                continue
            J = jump(18)
            tpos, vpos = take(15, 23)
            tneg, vneg = take(20, 28)
            tl, vl = take(29, 39)

            def extrem(t0, v0, f):
                if not len(t0):
                    return np.nan, np.nan
                i = f(v0)
                return t0[i], v0[i]

            top, sz = extrem(tpos, vpos, np.argmax)
            low, sz2 = extrem(tneg, vneg, np.argmin)
            late, sz3 = extrem(tl, vl, np.argmax)
            summary.append(
                dict(
                    sensor=name,
                    fit_start=a,
                    fit_end=b,
                    level_18_21_cm=ave(18, 21),
                    rise_local_cm=J,
                    pre_abs_rise_p95_cm=np.nanpercentile(abs(control), 95),
                    pre_abs_rise_max_cm=np.nanmax(abs(control)),
                    pre_abs_exceedance=(1 + np.count_nonzero(abs(control) >= abs(J)))
                    / (len(control) + 1),
                    peak_15_23_min=top,
                    peak_cm=sz,
                    trough_20_28_min=low,
                    trough_cm=sz2,
                    crest_29_39_min=late,
                    crest_cm=sz3,
                )
            )
            if interval == (-90, 12):
                paths[name] = (t, v)
                for ti, vi in zip(*take(-95, 55)):
                    ser.append(dict(sensor=name, time_min=ti, residual_cm=vi))
    writecsv(TAB / "early_pulse_tests.csv", summary)
    writecsv(TAB / "early_pulse_series.csv", ser)
    # Timing of the first rise (positive time difference) and decline on a common grid; evaluate the two series on the same one-minute grid.
    corr = []
    for other in ["KMMSI_rad", "bitu_ras", "bitu_rad", "davo_ras", "mala_rad"]:
        refs = paths["TBSSI_rad"]
        target = paths[other]
        for lo, hi in [(14, 26), (-80, -68), (-60, -48), (-40, -28), (-20, -8)]:
            rs = []
            for lag in range(-4, 5):
                grid = np.arange(lo, hi + 1) + 0.317
                a = np.interp(grid, *refs)
                b = np.interp(grid + lag, *target)
                rs.append(np.corrcoef(np.diff(a), np.diff(b))[0, 1])
            k = np.nanargmax(rs)
            corr.append(
                dict(
                    station=other,
                    start_min=lo,
                    end_min=hi,
                    zero_lag_diff_corr=rs[4],
                    best_lag_target_min=k - 4,
                    best_diff_corr=rs[k],
                )
            )
    writecsv(TAB / "early_pulse_correlations.csv", corr)


def travel():
    x, y, h = primary()
    src = ARR / "station_seconds"
    fields = {k: np.load(src / (k + ".npy"), mmap_mode="r") for k in PICKS}
    # Use the whole regional grid for geographic reach. The focal boxes on the map contain the changing northern boundary.
    T = fields["TBSSI"]
    K = fields["KMMSI"]
    B = fields["bitu"]
    keys = [k for k in PICKS if k not in ("KMMSI", "TBSSI")]
    fit = []
    regions = []
    for pick in [19.0, 22.317, 24.317, 34.317]:
        reach = T <= round(60 * (pick + 2))
        j, i = np.nonzero(reach)
        mid = T <= round(60 * pick)
        jj, ii = np.nonzero(mid)
        regions.append(
            dict(
                pick_min=pick,
                max_north_exact=y[jj].max(),
                max_north_plus2=y[j].max(),
                max_north_minus2=y[np.nonzero(T <= round(60 * (pick - 2)))[0]].max(),
                min_kema_min=K[j, i].min() / 60,
                min_bitung_min=B[j, i].min() / 60,
            )
        )
        for test in ("two_sided", "upper_bound"):
            best = (np.inf, 0, 0, 0)
            for j0 in range(0, len(y), 128):
                sl = slice(j0, j0 + 128)
                diff = np.zeros(T[sl].shape, np.float32)
                valid = T[sl] < 65535
                hits = np.zeros_like(diff, dtype=np.uint8)
                for k in keys:
                    dt = abs(fields[k][sl].astype(float) / 60 - PICKS[k][0])
                    diff += np.maximum(dt - 2, 0)
                    valid &= fields[k][sl] < 65535
                    hits += dt <= 2
                dt = T[sl].astype(float) / 60 - pick
                if test == "two_sided":
                    dt = abs(dt)
                hits += dt <= 2
                diff += np.maximum(dt - 2, 0)
                diff[~valid] = np.inf
                j1, i1 = np.unravel_index(np.argmin(diff), diff.shape)
                if diff[j1, i1] < best[0]:
                    best = (diff[j1, i1], j1 + j0, i1, int(hits[j1, i1]))
            f, j1, i1, num = best
            fit.append(
                dict(
                    talengen_pick=pick,
                    type=test,
                    n=len(keys) + 1,
                    best_lon=x[i1],
                    best_lat=y[j1],
                    mean_excess_min=f / (len(keys) + 1),
                    n_fit_band_or_upper=num,
                )
            )
    idx = (T <= round(60 * 21)) & (K <= round(60 * 24.3))
    count = int(idx.sum())
    add = dict(
        talengen_kema_feasible_count=count,
        min_Talengen_Bitung_common_deadline_min=float(np.min(np.maximum(T, B))) / 60,
        min_Talengen_Kema_common_deadline_min=float(np.min(np.maximum(T, K))) / 60,
        all_three_min_common_deadline_min=float(np.min(np.maximum(np.maximum(T, K), B))) / 60,
    )
    for r in regions:
        r.update(add)
    writecsv(TAB / "talengen_pick_reach.csv", regions)
    writecsv(TAB / "talengen_pick_fit.csv", fit)


if __name__ == "__main__":
    analyse()
    travel()
