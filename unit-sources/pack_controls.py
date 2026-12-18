# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Reduce direct full-source records and reciprocal fields to the samples in the sensitivity tests."""

import argparse
from pathlib import Path

import numpy as np

from contract import RECEIVERS, area, grid, read_snapshots, section
from units import HERE, MINUTE, NAMES, RUNS, SNAP, query, read_grid

IDS = (5, 1, 6)


def samples(folder, number, times):
    t, z = np.loadtxt(folder / f"tgs{number:06d}", skiprows=1, usecols=(2, 4), unpack=True)
    if np.any(np.diff(t) <= 0) or t[-1] < max(times) or not np.all(np.isfinite(z)):
        raise ValueError(f"Incomplete record in {folder}")
    return np.interp(times, t, z, left=0.)


def pack(args):
    records = dict(minute=MINUTE, time_s=SNAP, gauge_id=np.array(IDS))
    x, y, h = grid("SD02")
    cut = section(x, y)
    wet = h[cut] > 0.
    weights = area(x[cut[1]], y[cut[0]]) * wet
    fields = []
    up = {int(r["id"]): float(r["land_pair_up_m"]) for r in RECEIVERS}
    records["receiver_m"] = np.array([up[n] for n in IDS])
    for name in ("pair", "projection", "fine", "small"):
        folder = args.runs / ("direct_" + name)
        records[name + "_m"] = np.stack([samples(folder, n, query(NAMES[n])) for n in IDS])
        if name in ("pair", "projection"):
            source = read_grid(folder / "disp/disp.SD02.grd")[2][cut]
            fields.append((source * weights).ravel())
    predictions = []
    for gid in IDS:
        row, = [r for r in RECEIVERS if int(r["id"]) == gid]
        label = row["label"]
        if args.crops:
            frames = np.load(args.crops / (label + ".npy"), mmap_mode="r")
        else:
            frames = np.stack(list(read_snapshots(args.runs / label, cut, wet)))
        volume = float(row["volume_m3"]) / 1.e6
        values = frames.reshape(len(SNAP), -1)
        predictions.append([values @ f / volume for f in fields])
    records["rec_pair_m"], records["rec_projection_m"] = np.stack(predictions, axis=1)
    for name, folder, gid in (("v2_outer", args.runs / "direct_v2", 1),
                              ("kk_outer", args.runs / "direct_kk", 1),
                              ("v2_inside", args.runs / "nested_v2", 101),
                              ("kk_inside", args.runs / "nested_kk", 101),
                              ("v2_bay", args.runs / "nested_v2", 401)):
        records[name + "_m"] = samples(folder, gid, SNAP)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out, **records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--crops", type=Path, help="Pre-cut SD02 fields, one label.npy per gauge")
    parser.add_argument("--out", type=Path, default=HERE / "results/controls.npz")
    pack(parser.parse_args())
