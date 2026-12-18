# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Validate NOAA June tuples, quantify the first long wave and check the control series."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from records import ROOT, RES, ORIGIN, mad, components
import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import netcdf_file


def read(path):
    rows = [s.split() for s in path.read_text().splitlines() if s.startswith("2026 06")]
    table = pd.DataFrame(rows, columns="year month day hour minute second typ height".split()).astype(
        float
    )
    return (
        pd.DataFrame(
            {
                "utc": pd.to_datetime(table.iloc[:, :6].astype(int)),
                "typ": table.typ.astype(int),
                "m": table.height,
            }
        )
        .sort_values(["utc", "typ"])
        .reset_index(drop=True)
    )


def lp(v, period):
    return signal.sosfiltfilt(signal.butter(4, 2 / period, output="sos"), v)


def main():
    raw = read(ROOT / "data/ndbc/june.txt")
    other = read(ROOT / "data/comparison/52405_2026.txt")
    count = raw.groupby("typ").size().to_dict()
    same = raw.equals(other)
    print("NDBC June ASCII counts", count, "exact match with second record", same)
    if (ROOT / "data/ndbc/52405t2026.nc").exists():
        with netcdf_file(ROOT / "data/ndbc/52405t2026.nc", mmap=False) as nc:
            tnc = pd.to_datetime(nc.variables["time"][:].copy(), unit="s")
            ht = nc.variables["height"][:].ravel().astype(float)
            ty = nc.variables["event_mode"][:].ravel().astype(int)
            coords = [nc.variables[s][:].item() for s in ["latitude", "longitude"]]
        nx = pd.DataFrame({"utc": tnc, "typ": ty, "nc": ht})
        valid = raw[raw.m < 9000].copy()
        joint = valid.merge(nx, on=["utc", "typ"])
        print(
            "June tuples types",
            count,
            "exact match supplied",
            same,
            "NDBC netCDF joint",
            len(joint),
            "of",
            len(valid),
            "maximum difference m",
            np.max(abs(joint.m - joint.nc)),
            "coordinates",
            coords,
        )
    raw["minutes"] = (raw.utc - ORIGIN).dt.total_seconds() / 60
    raw["valid"] = raw.m < 9000
    raw.to_csv(RES / "dart_native.csv.gz", index=False)
    d = raw[raw.valid].copy()
    minute = d[(d.typ == 2) & (d.utc.dt.second == 0)]
    sh = d[(d.typ == 2) & (d.utc.dt.second == 45)].copy()
    compare = sh.assign(whole=sh.utc.dt.floor("min")).merge(minute, left_on="whole", right_on="utc")
    print(
        "repeat :45 identical same minute",
        np.sum(abs(compare.m_x - compare.m_y) < 1e-8),
        "of",
        len(compare),
    )
    clock = d[d.typ == 1].copy()
    gt = minute.minutes.to_numpy()
    raw_m = minute.m.to_numpy()
    period = np.array([12.42060, 12, 12.65835, 23.93447, 25.81934, 24, 6.21030]) * 60
    quiet = clock[(clock.minutes < 0) | (clock.minutes > 2 * 1440)]
    X = components(quiet.minutes, period)
    c = np.linalg.lstsq(X, quiet.m, rcond=None)[0]
    harm = components(gt, period) @ c
    # Four-day baseline for a separate local 100/140/180 minute low-pass. Quarter-hour points constrain only the slow tide outside minute mode.
    combo = pd.concat([clock, minute]).sort_values(["utc", "typ"]).drop_duplicates("utc", keep="last")
    u = np.arange(-2 * 1440 + 0.3, 2 * 1440 + 0.3)
    h = np.interp(u, combo.minutes, combo.m)
    baselines = {"harmonic": harm}
    anchors = ((gt >= -90) & (gt <= -6)) | ((gt >= 48) & (gt <= 76)) | ((gt >= 155) & (gt <= 252))
    trend = np.polynomial.Polynomial.fit(gt[anchors], (raw_m - harm)[anchors], 3)
    baselines["harmonic_local"] = harm + trend(gt)
    for cutoff in [100, 140, 180]:
        baselines[f"local{cutoff}"] = np.interp(gt, u, lp(h, cutoff))
    rec = pd.DataFrame(
        {
            "utc": minute.utc.to_numpy(),
            "minute": gt,
            "raw_m": raw_m,
            "seismic_window": ((gt >= 0) & (gt < 45)) | ((gt >= 81) & (gt <= 86)),
        }
    )
    summary = []
    for label, base in baselines.items():
        rec["tide_" + label + "_m"] = base
        z = (raw_m - base) * 100
        for cut in [5, 6, 7]:
            for mask in ["raw", "bridged"]:
                v = z.copy()
                if mask == "bridged":
                    keep = ~(((gt >= 0) & (gt < 45)) | ((gt >= 81) & (gt <= 86)))
                    v = np.interp(gt, gt[keep], v[keep])
                v = lp(v, cut)
                v -= np.median(v[(gt >= 48) & (gt <= 75)])
                key = f"{label}_{cut}_{mask}_cm"
                rec[key] = v

                def extreme(a, b, highest):
                    ids = np.flatnonzero((gt >= a) & (gt <= b))
                    i = ids[np.argmax(v[ids]) if highest else np.argmin(v[ids])]
                    return gt[i], v[i]

                t1, c1 = extreme(86, 96, True)
                t2, c2 = extreme(95, 104, False)
                t3, c3 = extreme(100, 113, True)
                noise = mad(v[(gt >= -85) & (gt <= -8)])
                gate = max(3 * noise, 0.22)
                cand = np.flatnonzero((gt >= 80) & (gt <= t1) & (v >= gate))
                summary.append(
                    dict(
                        tide=label,
                        lowpass_min=cut,
                        seismic_treatment=mask,
                        pre_mad_cm=noise,
                        pre_rms_cm=np.std(v[(gt >= -85) & (gt <= -8)]),
                        crossing_min=gt[cand[0]] if len(cand) else np.nan,
                        crest_min=t1,
                        crest_cm=c1,
                        trough_min=t2,
                        trough_cm=c2,
                        next_crest_min=t3,
                        next_crest_cm=c3,
                        crest_spacing_min=t3 - t1,
                        double_halfcycle_min=2 * (t2 - t1),
                    )
                )
    rec["sea_level_for_fit_m"] = rec.local140_6_bridged_cm.where(~rec.seismic_window) / 100
    supplied = pd.read_csv(ROOT / "data/comparison/DART52405_figure_data.csv")
    uref = (pd.to_datetime(supplied.utc_time) - ORIGIN).dt.total_seconds() / 60
    keep = (gt >= 86) & (gt <= 190)
    alt = np.interp(gt[keep], uref, supplied.resid_LPsubtract_method2_cm)
    test = rec.local140_6_raw_cm.to_numpy()[keep]
    print(
        "Rashidi smoothed residual comparison, +86 to +190 min: r, RMS cm",
        np.corrcoef(alt, test)[0, 1],
        np.sqrt(np.mean((test - alt) ** 2)),
    )
    rec.to_csv(RES / "dart_cleaned.csv", index=False, float_format="%.5f")
    pd.DataFrame(summary).to_csv(RES / "dart_sensitivity.csv", index=False, float_format="%.5f")
    print(pd.DataFrame(summary).query("lowpass_min==6").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
