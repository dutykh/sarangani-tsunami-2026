# Author: Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Compare two lag searches on unchanged filtered records, then isolate the leading waves."""
import zipfile

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

import compare_features as cf
from reduce import EARLY, HERE, RESULTS, gauge_path

RECORDS = HERE / "records"
MINUTE = np.arange(-120., 841.)
TIME = MINUTE[1:]
SENSORS = {1: ("Talengen (TBSSI)", "TBSSI_rad"), 2: ("Davao", "davo_ras"),
           3: ("Bitung", "bitu_ras"), 4: ("Kema (KMMSI)", "KMMSI_rad"),
           6: ("Malakal", "mala_rad"), 5: ("DART 52405", "DART")}


def detide(z):
    b, a = butter(4, 3 / (48510 / 2) / (.5 / 60))
    return z - filtfilt(b, a, z)


def coastal(sensor, kind):
    f = RECORDS / "tidegauges" / f"{sensor}_{kind}.csv"
    return np.loadtxt(f, delimiter=",", skiprows=1, usecols=(0, 1), unpack=True)


def original_observation(gid, sensor):
    """Retain the original origin second, tide estimate and Talengen outage."""
    if gid == 5:
        d = np.loadtxt(RECORDS / "dart" / "52405_noaa_LPsubtract_1min.txt")
        return np.interp(MINUTE * 60, d[:, 0]*60, d[:, 1]/100, left=np.nan, right=np.nan)
    t, z = coastal(sensor, "raw")
    level = detide(np.interp(MINUTE * 60, t * 60, z))
    level[(MINUTE < t[0]) | (MINUTE > t[-1])] = np.nan
    if gid == 1:
        level[(MINUTE > 292) & (MINUTE < 412)] = np.nan
    return level


def original_model(t, z):
    seconds = MINUTE * 60
    level = np.interp(seconds, np.r_[0, t], np.r_[0, z], left=0.)
    tail = seconds > t[-1]
    level[tail] = z[-1] * np.exp(-(seconds[tail]-t[-1])/1800.)
    model = detide(level)
    model[tail] = np.nan
    return model


def compare(gid, source, observed, model):
    lo, hi = (60, 200) if gid == 5 else (60 if gid == 6 else 0, 240)
    window = (MINUTE >= lo) & (MINUTE <= hi) & np.isfinite(observed + model)
    # This intentionally keeps an unshifted mask. For negative lags the last
    # model samples may be absent, invalidating a complete correlation.
    lags = np.arange(-15, 16)
    coef = [np.corrcoef(observed[window], np.roll(model, k)[window])[0, 1] for k in lags]
    old = np.nanargmax(coef)
    k, best, zero, count = cf.best_offset(observed[1:], model[1:], TIME, lo, hi)
    return dict(id=gid, station=SENSORS[gid][0], source=source,
                valid_negative_lags_original=np.isfinite(coef[:15]).sum(),
                old_lag_min=lags[old], new_lag_min=k, old_corr_at_lag=coef[old],
                new_corr_at_lag=best, old_corr_zero=coef[15], new_corr_zero=zero,
                n_old=window.sum(), n_fixed_all_lags=count)


def leading(sensor, threshold):
    """A first sustained crossing followed by one and a half fitted periods."""
    raw, _ = coastal(sensor, "raw")
    t, z = coastal(sensor, "detided")
    raw, t = raw - 1/60, t - 1/60
    y = np.interp(TIME, t, z, left=np.nan, right=np.nan)
    for i in np.flatnonzero(np.diff(raw) > 2.01):
        y[(TIME > raw[i]) & (TIME < raw[i+1])] = np.nan
    y[(TIME < raw[0]) | (TIME > raw[-1])] = np.nan
    active = (TIME >= 0) & (TIME <= 180) & (abs(y) >= threshold)
    i = np.flatnonzero(active[:-1] & active[1:] & (y[:-1]*y[1:] > 0))[0]
    start = TIME[i]
    sel = (TIME >= start) & (TIME <= start+120) & np.isfinite(y)
    u = TIME[sel]-start
    w = np.sqrt(np.hanning(121)[u.astype(int)])
    freq = np.linspace(1/45, 1/7, 801)
    err = []
    for f in freq:
        phase = 2*np.pi*f*u
        design = np.column_stack([np.ones(len(u)), u/120, np.cos(phase), np.sin(phase)])*w[:, None]
        fit = np.linalg.lstsq(design, y[sel]*w, rcond=None)[0]
        err.append(np.sum((design @ fit-y[sel]*w)**2))
    return y, start, start + 1.5/freq[np.argmin(err)]


def main():
    cf.check_offsets()
    heights = cf.read_uplift_table(HERE / "instrument_uplift.csv")
    lags, cycles = [], []
    with zipfile.ZipFile(HERE / "jagurs.zip") as archive:
        for gid, (label, sensor) in SENSORS.items():
            o = original_observation(gid, sensor)
            if gid in (1, 3):
                station = label.split()[0]
                y, first, end = leading(sensor, cf.THRESHOLDS[station])
            for source in EARLY[:3]:
                t, z, _, _ = cf.read_tgs(gauge_path(zipfile.Path(archive), source, gid))
                lags.append(compare(gid, source, o, original_model(t, z)))
                if gid not in (1, 3):
                    continue
                level = np.interp(TIME*60, np.r_[0, t], np.r_[0, z], left=0., right=np.nan)
                level[TIME > 0] -= heights[source, station]
                for window, lo, hi in (("first", first, end), ("full", 0, 240)):
                    lag, best, zero, count = cf.best_offset(y, level, TIME, lo, hi)
                    ids = np.flatnonzero((TIME >= lo) & (TIME <= hi) & np.isfinite(y+level))
                    peak = ids[np.argmax(abs(level[ids]))]
                    cycles.append(dict(source=source, station=station, window=window,
                                       start_min=lo, end_min=hi, n_all_lags=count, corr_zero=zero,
                                       best_lag_min=lag, corr_best=best, model_peak_min=TIME[peak],
                                       model_largest_signed_m=level[peak]))
    df = pd.DataFrame(lags)
    ref = pd.read_csv(HERE / "original_signals_lag_only.csv")
    pd.testing.assert_frame_equal(ref, df, check_exact=False, atol=1.e-10, rtol=0.)
    print(f"Advances lost in {(df.valid_negative_lags_original == 0).sum()}/{len(df)} pairs, "
          f"{(df.new_lag_min != df.old_lag_min).sum()} offsets changed")
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "lag_comparison.csv", index=False)
    scores = pd.DataFrame(cycles)
    scores.to_csv(RESULTS / "leading_cycles.csv", index=False)
    print(scores[["source", "station", "window", "corr_best", "model_peak_min"]].to_string(index=False))


if __name__ == "__main__":
    main()
