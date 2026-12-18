# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Evaluate the six-grid nonlinear predictions on the time windows of the joint inversions."""
import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

import compare_features as cf
from reduce import HERE, ROOT, RESULTS, JOINT, V2, gauge_path, long_records

# Gauge number, time window (min), noise (m) and allowance for model error (m).
WINDOWS = {"Talengen": (1, 21, 110, .00993, .12), "Davao": (2, 23, 50, .01454, .055),
           "Bitung": (3, 47, 110, .0075, .045), "Kema": (4, 47, 110, .02466, .05),
           "DART": (5, 85, 110, .0009, .002), "Malakal": (6, 95, 150, .00391, .008)}
CLOCK = cf.minutes(150)


def records():
    coastal = long_records()
    # Preserve inversion precision by starting with the full pressure residual.
    df = cf.dart_record(HERE / "records" / "dart" / "52405_2026.txt")
    df["residual_m"] = np.round(df.residual_m, 5)
    return {**coastal, "DART": df}


def heights(source):
    loc = ROOT / "final" / source / "vertical" if source in JOINT else ROOT / "early" / source
    folder = loc / "disp.multrupt"
    up = cf.uplift_from_grids(folder)
    for station, number, point in (("Kema", 4, (1.35796, 125.077)), ("Malakal", 1, (7.3282, 134.45))):
        x, y, z = cf.read_grid(folder / f"disp.SD{number:02d}.000.grd")
        up[station] = float(RegularGridInterpolator((y, x), z)(point))
    return up


def prediction(native, station, record, up):
    """Separate the propagating wave from the shift of the instrument. Only the former has a gain."""
    t, z, depth, _ = native
    assert t[-1] >= 9000 and np.isfinite(z).all() and depth > 0
    dense = np.r_[0., t/60]
    wave = cf.matched(station, dense, np.r_[0., z], 0., 150, record, cf.DART_DELAY)
    bed = cf.matched(station, dense, np.zeros_like(dense), up, 150, record, cf.DART_DELAY)
    y = cf.observed(record, 150)
    _, start, end, noise, floor = WINDOWS[station]
    mask = (CLOCK >= start) & (CLOCK <= end) & np.isfinite(y)
    sigma = np.full(mask.sum(), np.hypot(noise, floor))
    gain = 1.
    if station == "Talengen":
        early = CLOCK[mask] < 27
        sigma[early] = np.hypot(sigma[early], .09)
        a = wave[mask] / sigma
        b = (y-bed)[mask] / sigma
        gain = max(0., (a @ b) / (a @ a))
    return gain*wave + bed, y, mask, sigma, gain, depth


def score(cases):
    obs = records()
    summary, sites, troughs = [], [], []
    for source in (*JOINT, "KK_USGSGRID", V2):
        up = heights(source)
        for tal in ([1] if source == "KK_USGSGRID" else [1, 101]):
            key = dict(source=source, Talengen_id=tal)
            errors, ratios = {}, {}
            row = key.copy()
            for name, (num, *_) in WINDOWS.items():
                gid = tal if name == "Talengen" else num
                native = cf.read_tgs(gauge_path(cases, source, gid))
                pred, y, mask, sigma, gain, depth = prediction(native, name, obs[name], up[name])
                if name == "Talengen":
                    row.update(Talengen_depth_m=depth, gain=gain)
                    # The harbour comparison uses the actual model amplitude, before gain fitting.
                    raw = cf.matched(name, np.r_[0., native[0]/60], np.r_[0., native[1]], up[name],
                                     150, obs[name], cf.DART_DELAY)
                    low, minute = cf.extremum(raw, CLOCK, 88, 99, -1)
                    troughs.append(dict(**key, depth_m=depth, trough_m=low, time_min=minute,
                                        level_94_3_m=raw[94]))
                e = (pred-y)[mask]
                errors[name] = e
                ratios[name] = np.sum((e/sigma)**2) / np.sum((y[mask]/sigma)**2)
                sites.append(dict(**key, station=name, gauge=gid, depth_m=depth, static_m=up[name],
                                  gain=gain, n=mask.sum(), rms_mm=1000*np.sqrt(np.mean(e**2)),
                                  weighted_ratio=ratios[name]))
            for n in (4, 5, 6):
                names = [s for s in WINDOWS if (s != "Malakal" or n == 6) and (s != "Davao" or n > 4)]
                err = np.concatenate([errors[s] for s in names])
                row[f"n{n}"] = len(err)
                row[f"pooled{n}_mm"] = 1000*np.sqrt(np.mean(err**2))
                row[f"mean_ratio{n}"] = np.mean([ratios[s] for s in names])
            assert row["n5"] == 248 and row["n6"] == 293
            summary.append(row)
    RESULTS.mkdir(exist_ok=True)
    table = pd.DataFrame(summary)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    table.to_csv(RESULTS / "sixgrid_scores.csv", index=False)
    pd.DataFrame(troughs).to_csv(RESULTS / "sixgrid_troughs.csv", index=False)
    pd.DataFrame(sites).to_csv(RESULTS / "sixgrid_sites.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Parent of case directories in place of jagurs.zip")
    args = parser.parse_args()
    if args.runs is None:
        with zipfile.ZipFile(HERE / "jagurs.zip") as archive:
            score(zipfile.Path(archive))
    else:
        score(args.runs)
