# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Compare USGS v2 across two JAGURS configurations, COMCOT and GeoClaw."""
import argparse
import csv
from pathlib import Path
import zipfile

import numpy as np

import compare_features as cf


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
NAMES = ["Talengen", "Davao", "Bitung", "Kema", "DART 52405", "Malakal", "Kiamba",
         "Kalamansig", "Maasim", "Zamboanga", "Mati", "Glan"]
PANELS = {5: "dart", 1: "TBSSI_rad", 2: "davo_ra2", 3: "bitu_ras", 4: "KMMSI_rad",
          8: None, 10: None, 11: None}


def observed(channel):
    records = HERE / "records"
    if channel == "dart":
        return np.loadtxt(records / "dart" / "52405_residual_1min.txt", usecols=(0, 3)).T
    return np.loadtxt(records / "tidegauges" / f"{channel}_detided.csv", delimiter=",", skiprows=1).T


def comcot(other, kind, i):
    folder = other / "comcot" / f"USGS_v2_{kind}"
    with (folder / "time.dat").open() as f:
        t = np.loadtxt(f)
    with (folder / f"ts_record{i:04d}.dat").open() as f:
        z = np.loadtxt(f, usecols=0)
    return t, z


def geoclaw(other, gid):
    path = other / "geoclaw" / "_output_USGS_v2" / f"gauge{gid:05d}.txt"
    with path.open() as f:
        t, h, eta = np.loadtxt(f, usecols=(1, 2, 5)).T
    keep = np.r_[True, np.diff(t) > 0]
    return t[keep], np.where(h[keep] > 0, eta[keep], np.nan)


def jagurs(folder, gid):
    t, z, depth, _ = cf.read_tgs(folder / f"tgs{gid:06d}")
    # The static displacement is fully applied at the second step (0.8 s).
    return t, z - z[1], depth


def features(t, z, threshold):
    w = (t <= 4 * 3600) & np.isfinite(z)
    t, z = t[w], z[w]
    i, j = np.argmax(z), np.argmin(z)
    first = np.nonzero(np.abs(z) >= threshold)[0]
    onset = (t[first[0]] / 60., z[first[0]]) if len(first) else (np.nan, np.nan)
    return dict(crest_m=z[i], crest_min=t[i] / 60., trough_m=z[j], trough_min=t[j] / 60.,
                first_min=onset[0], first_m=onset[1], offset_m=0.)


def compare(ta, za, tb, zb):
    grid = np.arange(0., 180*60 + 1, 60.)
    a = np.interp(grid, ta, np.nan_to_num(za))
    b = np.interp(grid, tb, np.nan_to_num(zb))
    rms = np.sqrt(np.mean((a-b)**2))
    r = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan
    return rms, r, np.sqrt(np.mean(a**2))


def write(path, rows, digits):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: (f"{v:.{digits}f}" if isinstance(v, float) else v) for k, v in row.items()})


def reduce(runs, other, check):
    rows, pairs = [], []
    jag, external = {}, {}
    for i, name in enumerate(NAMES, 1):
        threshold = .001 if i == 5 else .02
        gid = i if i <= 6 else i + 4
        tj, zj, depth = jagurs(runs / "USGS_v2", 400+i)
        t2, z2, _ = jagurs(runs / "USGS_v2_2grids", 400+i)
        tc, zc = comcot(other, "static", i)
        tk, zk = comcot(other, "kin", i)
        # The finite rupture develops the same static offset over several seconds.
        zk, zc = zk - zc[0], zc - zc[0]
        series = {"JAGURS at COMCOT point": (tj, zj), "JAGURS, two outer grids": (t2, z2),
                  "COMCOT static": (tc, zc), "COMCOT kin": (tk, zk)}
        tg, zg = geoclaw(other, gid)
        if np.isfinite(zg).any():
            t0, z0, geo_depth = jagurs(runs / "USGS_v2", 500+gid)
            series["GeoClaw"] = (tg, zg - zg[np.isfinite(zg)][0])
            series["JAGURS at GeoClaw point"] = (t0, z0)
        for label, (t, z) in series.items():
            ref = "JAGURS at GeoClaw point" if label == "GeoClaw" else "JAGURS at COMCOT point"
            rms, r, size = compare(*series[ref], t, z)
            # This column identifies the common six-grid comparison point in each pair.
            d = geo_depth if "GeoClaw" in label else depth
            rows.append(dict(point=name, series=label, jagurs_depth_m=d, **features(t, z, threshold),
                             rms_vs_jagurs_m=rms, corr_vs_jagurs=r, rms_jagurs_m=size))
        np.testing.assert_array_equal(tc, tk)
        a, b = features(tc, zc, threshold), features(tk, zk, threshold)
        pairs.append(dict(point=name, corr_180min=compare(tc, zc, tk, zk)[1],
                          corr_4h=np.corrcoef(zc, zk)[0, 1],
                          crest_change_pct=100 * (zk.max()/zc.max() - 1),
                          trough_change_pct=100 * (zk.min()/zc.min() - 1),
                          peak_change_pct=100 * (np.max(abs(zk)) / np.max(abs(zc)) - 1),
                          onset_change_min=b["first_min"] - a["first_min"]))
        if i in PANELS:
            np.testing.assert_array_equal(tj, t2)
            np.testing.assert_array_equal(tj, jag.setdefault("time_s", tj))
            np.testing.assert_array_equal(tc, external.setdefault("time_s", tc))
            jag[f"six_{i}_m"], jag[f"two_{i}_m"] = zj, z2
            external[f"static_{i}_m"] = zc
            if np.isfinite(zg).any():
                external[f"geo_{i}_s"] = tg
                external[f"geo_{i}_m"] = np.nan_to_num(zg) - np.nan_to_num(zg)[0]
            if PANELS[i]:
                external[f"obs_{i}_min"], external[f"obs_{i}_m"] = observed(PANELS[i])
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "usgs_v2_codes_features.csv"
    write(out, rows, 4)
    write(RESULTS / "static_kinematic.csv", pairs, 7)
    if check and out.read_text() != (HERE / out.name).read_text():
        raise ValueError("The three-code comparison differs from the recorded results")
    np.savez_compressed(RESULTS / "codes_jagurs.npz", **jag)
    np.savez_compressed(RESULTS / "codes_external.npz", **external)
    print(f"{len(rows)} series compared at {len(pairs)} stations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Case folders containing JAGURS gauge series")
    args = parser.parse_args()
    with zipfile.ZipFile(HERE / "other_codes.zip") as external:
        if args.runs is None:
            with zipfile.ZipFile(HERE / "jagurs.zip") as archived:
                reduce(zipfile.Path(archived), zipfile.Path(external), True)
        else:
            reduce(args.runs, zipfile.Path(external), False)
