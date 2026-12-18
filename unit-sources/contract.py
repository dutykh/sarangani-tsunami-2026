# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Integrate reciprocal JAGURS fields against the 186 Gaussian initial elevations."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from units import DEPTH, HERE, RUNS, SNAP, UNITS, read_grid, read_rows

RECEIVERS = read_rows("receivers.csv")
EARTH_KM = 6371.


@lru_cache(maxsize=2)
def grid(name):
    return read_grid(DEPTH[name])


def area(x, y):
    """Area of a spherical longitude-latitude cell, in square kilometres."""
    return (EARTH_KM**2 * np.deg2rad(x[1] - x[0]) * 2.
            * np.sin(np.deg2rad(y[1] - y[0]) / 2.) * np.cos(np.deg2rad(y))[:, None])


def impulse(name, x, y, h, receiver):
    """Centre the 1 mm source on the actual recorder, including its wet mask."""
    native = receiver["grid"]
    xx, yy, _ = grid(native)
    lon, lat = xx[int(receiver["column"])], yy[int(receiver["row"])]
    radius = float(receiver["width_cells"]) * EARTH_KM * np.deg2rad(xx[1] - xx[0])
    east = EARTH_KM * np.deg2rad(x - lon) * np.cos(np.deg2rad(lat))
    north = EARTH_KM * np.deg2rad(y - lat)
    z = float(receiver["amplitude_m"]) * np.exp(-(north[:, None]**2 + east**2) / radius**2)
    z[h <= 0.] = 0.
    if native == name:
        volume = (z.astype("f") * area(x, y)).sum() * 1e6
        np.testing.assert_allclose(volume, float(receiver["volume_m3"]), rtol=1e-10)
    return z


def section(x, y):
    """The SD02 rectangle 124.3 to 126 E, 4.2 to 6.5 N, including its edges."""
    return (slice(*np.searchsorted(y, [4.2 - 1e-7, 6.5 + 1e-7])),
            slice(*np.searchsorted(x, [124.3 - 1e-7, 126. + 1e-7])))


def read_snapshots(folder, crop, wet):
    """Read the 30 s SD02 fields, excluding dry cells and rejecting gaps at sea."""
    x, y, depth = grid("SD02")
    for k in range(1, len(SNAP) + 1):
        path = folder / f"SD02.{60*k:08d}.grd"
        xx, yy, values = read_grid(path)
        np.testing.assert_allclose(xx, x, rtol=0, atol=2e-5)
        np.testing.assert_allclose(yy, y, rtol=0, atol=2e-5)
        z = values[crop]
        # A vanishingly small positive depth can be zero in the solver.
        missing = ~np.isfinite(z) | (np.abs(z) > 1.e8)
        if (missing & (depth[crop] > 1.e-6)).any() or np.any(np.abs(z[wet & ~missing]) >= .2):
            raise ValueError(f"Invalid reciprocal elevation in {path}")
        yield np.where(wet & ~missing, z, 0.).astype("f")


def integrate(receiver, folder, crops=None):
    """Return the response in metres for each unit and time.

    The Gaussian is separable, so two one-dimensional sums replace the full
    spatial integral. The volume includes land truncation at the receiver.
    """
    x, y, h = grid("SD02")
    cut = section(x, y)
    wet = h[cut] > 0.
    x, y = x[cut[1]], y[cut[0]]
    if crops is None:
        fields = read_snapshots(folder, cut, wet)
    else:
        a = np.load(crops / (receiver["label"] + ".npy"), mmap_mode="r")
        if a.shape != (len(SNAP), len(y), len(x)):
            raise ValueError("Unexpected SD02 crop dimensions")
        fields = iter(a)
    lon, lat, radius = (np.array([float(row[key]) for row in UNITS])[:, None]
                        for key in ("lon", "lat", "radius_km"))
    u = np.exp(-(((x - lon) * (111.195 * np.cos(np.deg2rad(lat)))) / radius)**2)
    v = np.exp(-(((y - lat) * 111.195) / radius)**2)
    weights = area(x, y) / (float(receiver["volume_m3"]) / 1e6)
    records = np.empty((len(SNAP), len(UNITS)))
    for k in range(0, len(SNAP), 10):
        z = np.stack([next(fields) for _ in range(10)]) * weights
        records[k:k+10] = np.einsum("tyb,by->tb", z @ u.T, v)
        if k in (0, 180, 290):
            for j in (0, 79, 100, 185):
                direct = np.sum(z[0] * np.outer(v[j], u[j]))
                np.testing.assert_allclose(records[k, j], direct, rtol=0, atol=2e-10)
    return records.T


def pack(runs, out, crops=None):
    records = []
    for receiver in RECEIVERS:
        folder = runs / receiver["label"]
        records.append(integrate(receiver, folder, crops))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, eta_m=np.stack(records, axis=1),
                        label=[r["label"] for r in RECEIVERS],
                        unit_id=[int(u["id"]) for u in UNITS],
                        gauge_id=[int(r["id"]) for r in RECEIVERS], time_s=SNAP)
    print(f"Integrated {len(SNAP)} fields at each of {len(records)} gauges against {len(UNITS)} sources.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--crops", type=Path, help="Pre-cut SD02 fields, one label.npy per gauge")
    parser.add_argument("--out", type=Path, default=HERE / "results/reciprocal.npz")
    args = parser.parse_args()
    pack(args.runs, args.out, args.crops)
