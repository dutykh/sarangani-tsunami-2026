# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Compare the reciprocal predictions with both samplings of all 186 direct runs."""

import argparse
import csv
from pathlib import Path

import numpy as np

from instruments import WINDOW, mask, resample, tide
from table_reciprocity import table
from units import DATA, GAUGES, HERE, MINUTE, NAMES, SNAP, UNITS, query, read_rows


def metrics(reference, model):
    a, b = reference.ravel(), model.ravel()
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Missing samples in a comparison window")
    return np.linalg.norm(a-b) / np.linalg.norm(a), np.corrcoef(a, b)[0, 1]


def compare(folder):
    ref = np.load(folder / "units_5s.npz")
    raw = np.load(folder / "direct_samples.npz")
    rec = np.load(folder / "reciprocal.npz")
    for data in (ref, raw, rec):
        np.testing.assert_array_equal(data["unit_id"], [int(r["id"]) for r in UNITS])
    for key in ("lon", "lat", "radius_km"):
        np.testing.assert_array_equal(ref["unit_" + key], [float(r[key]) for r in UNITS])
    for data in (raw, rec):
        np.testing.assert_array_equal(data["gauge_id"], list(NAMES))
    np.testing.assert_array_equal(ref["gauge_id"], [int(r["id"]) for r in GAUGES])
    np.testing.assert_array_equal(ref["time"], np.arange(0., 9001., 5.))
    np.testing.assert_array_equal(rec["time_s"], SNAP)
    np.testing.assert_array_equal(raw["time_min"], MINUTE)
    np.testing.assert_array_equal(raw["west_time_s"], SNAP)
    np.testing.assert_array_equal(rec["label"], [r["label"] for r in read_rows("receivers.csv")])
    direct, synthetic, time = ref["eta"], rec["eta_m"], ref["time"]
    minute, west = raw["minute_m"], raw["west_m"]
    records = []
    for j, (gid, station) in enumerate(NAMES.items()):
        k, = np.flatnonzero(ref["gauge_id"] == gid)
        if station in WINDOW:
            # The five-second archive is a separate sampling test. It cannot
            # resolve the native half-second values on the minute clock.
            t = query(station)
            packed = np.column_stack([np.interp(t, time, a, left=0.)
                                      for a in direct[:, k]])
            op = tide(station)[mask(station)]
            a = op @ minute[:, j].T
            b = op @ (resample(station) @ synthetic[:, j].T)
            c = op @ packed
            scope = "filtered"
        else:
            a = west[:, j - len(WINDOW)].T
            b = synthetic[:, j].T
            c = direct[:, k, 6::6].T.astype(float)
            scope = "full"
            np.testing.assert_array_equal(a.astype("f"), c)
        if a.shape != b.shape or c.shape != a.shape or a.shape[1] != 186:
            raise ValueError(f"Incompatible response arrays at {station}")
        error, corr = metrics(a, b)
        err5, corr5 = metrics(c, b)
        sampling, _ = metrics(a, c)
        records.append(dict(label=rec["label"][j], station=station, units=a.shape[1], samples=a.shape[0],
                            scope=scope, relative_rms=error, correlation=corr, relative_rms_5s=err5,
                            correlation_5s=corr5, sampling_rms=sampling))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses", type=Path, default=DATA)
    args = parser.parse_args()
    results = compare(args.responses)
    print("Direct records at the native time step")
    print(table(results))
    print("\nDirect records sampled every five seconds")
    print(table([dict(r, relative_rms=r["relative_rms_5s"], correlation=r["correlation_5s"])
                 for r in results], show_article=False))
    path = HERE / "results/reciprocity.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for r, saved in zip(results, read_rows("agreement.csv"), strict=True):
        for key in ("label", "station", "units", "samples", "scope"):
            if str(r[key]) != saved[key]:
                raise ValueError(f"Unexpected {key} for {r['station']}")
        for key in ("relative_rms", "correlation"):
            np.testing.assert_allclose(r[key], float(saved[key]), atol=5e-11, rtol=0)
