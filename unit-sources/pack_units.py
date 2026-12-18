# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Pack the 19 direct records from every Gaussian run and retain the native comparison samples."""

import argparse
from pathlib import Path

import numpy as np

from units import GAUGES, HERE, MINUTE, NAMES, RUNS, SNAP, UNITS, query

TIME = np.arange(0., 9001., 5.)
NATIVE = np.arange(0.5, 9001., 0.5)


def read_gauge(path, gid):
    with path.open() as stream:
        head = stream.readline()
        if f"No.={gid} " not in head:
            raise ValueError(f"Wrong gauge number in {path}")
        depth = float(head.split("depth=")[1].split()[0])
        t, z = np.loadtxt(stream, usecols=(2, 4), unpack=True)
    if not np.array_equal(t, NATIVE) or not np.isfinite(z).all():
        raise ValueError(f"Incomplete or invalid record in {path}")
    return z, depth


def pack(runs, out):
    ids = np.array([int(u["id"]) for u in UNITS])
    gauges = np.array([int(g["id"]) for g in GAUGES])
    if not np.array_equal(ids, np.arange(1, 187)) or len(gauges) != 19:
        raise ValueError("Expected 186 consecutive units and 19 gauges")
    eta = np.empty((len(ids), len(gauges), len(TIME)), dtype=np.float32)
    minute = np.empty((len(ids), 6, len(MINUTE)))
    west = np.empty((len(ids), 3, len(SNAP)))
    depth = np.empty(len(gauges))
    for k, number in enumerate(ids):
        folder = runs / f"u{number:03d}"
        for j, gid in enumerate(gauges):
            z, h = read_gauge(folder / f"tgs{gid:06d}", gid)
            if k and depth[j] != h:
                raise ValueError(f"Changed gauge depth in {folder} at {gid}")
            depth[j] = h
            # The first stored value is the first half-second reading.
            eta[k, j] = np.interp(TIME, NATIVE, z)
            if gid in NAMES:
                i = list(NAMES).index(gid)
                if i < 6:
                    minute[k, i] = np.interp(query(NAMES[gid]), NATIVE, z, left=0.)
                else:
                    west[k, i-6] = z[59::60]
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / "units_5s.npz", eta=eta, time=TIME, unit_id=ids,
                        unit_lon=[float(u["lon"]) for u in UNITS],
                        unit_lat=[float(u["lat"]) for u in UNITS],
                        unit_radius_km=[float(u["radius_km"]) for u in UNITS],
                        gauge_id=gauges, gauge_name=[g["name"] for g in GAUGES],
                        gauge_lon=[float(g["lon"]) for g in GAUGES],
                        gauge_lat=[float(g["lat"]) for g in GAUGES], gauge_depth_m=depth)
    np.savez_compressed(out / "direct_samples.npz", minute_m=minute, west_m=west,
                        unit_id=ids, gauge_id=list(NAMES), time_min=MINUTE, west_time_s=SNAP)
    print(f"Packed {len(ids)} units, {len(gauges)} gauges, {len(TIME)} five-second samples.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    pack(args.runs, args.out)
