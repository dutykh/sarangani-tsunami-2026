# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Rebuild the three fault meshes and their wet initial fields, and integrate the displaced water."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.interpolate import RectBivariateSpline

from elastic import field, Mesh
from geometry import GaussianProjection, static_displacements
from mechanics import dx, dy, directions, xy, ll
from records import read, get, save, GREENS, ROOT, RESULTS
from search import geom, complete, material
from sea_grid import cut, cropbox, bump_field
from sea_inverse import region, volumes, ridge_stats

UNITS = ROOT.parent / "unit-sources"


def planes(label):
    if label == "long":
        p = pd.read_csv(ROOT.parent / "seismic/data/models/subfaults_long_plane.csv", comment="#")
        assert (p.id.to_numpy() == np.arange(345) + 1).all()
        p = p.assign(
            sheet="long",
            rake=90.0,
            depth_km=p.depth_sl_km,
            i=np.r_[np.tile(np.arange(16), 15), np.tile(np.arange(16, 23), 15)],
            j=np.r_[np.repeat(np.arange(15), 16), np.repeat(np.arange(15), 7)],
        )
        assert (
            p.groupby("j").depth_km.nunique().max() == 1
            and p.iloc[:240].lat.min() > 5
            and p.iloc[240:].lat.max() < 5
        )
    else:
        assert label in ("double", "bend")
        # Extend the selected shallow sheet south by one row at unchanged spacing.
        a, b = [geom(*z) for z in json.loads(get("selection").query("model=='pair'").args.iloc[0])]
        c = b[b.i == 0].copy()
        c["i"] = -1
        s, d = directions(330, 60)
        c["lon"] -= 18 * s[0] / dx
        c["lat"] -= 18 * s[1] / dy
        b = pd.concat([b, c], ignore_index=True)
        if label == "bend":
            # Alternative southern strike aligns the updip edge with the ridge axis below 5 N.
            # Pin the updip corner. Otherwise leave the preferred northern two sheets intact.
            r = b[(b.i == 3) & (b.j == 0)].iloc[0]
            corner = np.r_[xy(r.lon, r.lat), -r.depth_km] - 9 * s - 6 * d
            st, dip = directions(350, 60)
            k = b.i < 3
            v = (
                corner[:, None]
                + st[:, None] * (18 * (b.i[k].values - 2.5))
                + dip[:, None] * (12 * (b.j[k].values + 0.5))
            )
            b.loc[k, "lon"], b.loc[k, "lat"] = ll(v[0], v[1])
            b.loc[k, "strike"] = 350.0
        p = pd.concat([a, b], ignore_index=True)
    p = complete(p)
    assert not p.duplicated(["sheet", "i", "j"]).any()

    props = material(p)
    p = p.assign(M_per_m=props["local"], M500_per_m=props["local_500"])
    ref = read(label + "_mesh")
    p = p[ref.columns]
    pd.testing.assert_frame_equal(p, ref, check_dtype=False, rtol=1e-9, atol=1e-8)
    save(label + "_mesh", p)
    return p


def axis(breaks, steps):
    return np.r_[
        *[
            np.linspace(a, b, int(np.ceil((b - a) / step)), endpoint=False)
            for a, b, step in zip(breaks, breaks[1:], steps)
        ],
        breaks[-1],
    ]


def knots(step):
    xx = axis([120, 123.8, 124.16, 126.29, 127, 135], [0.10, 0.025, step, 0.025, 0.1])
    yy = axis([0, 3.8, 4.11, 6.49, 7.12, 15], [0.10, 0.025, step, 0.025, 0.1])
    return xx, yy


def source_splines(mesh, w, step):
    xx, yy = knots(step)
    X, Y = np.meshgrid(xx, yy)
    u = np.concatenate(
        [
            field(mesh, x, y, w)
            for x, y in zip(np.array_split(X.ravel(), 32), np.array_split(Y.ravel(), 32))
        ]
    )
    funcs = [RectBivariateSpline(yy, xx, v.reshape(Y.shape)) for v in u.T]

    return funcs


def contract(label, patches, area, runs, crops):
    """The receiver pulses have known volume. Integrate before temporal interpolation."""
    sys.path.insert(0, str(UNITS))
    from contract import RECEIVERS, read_snapshots

    wave = np.empty((300, 6, len(patches)))
    # Process one receiver at a time, accumulating scalar products in double precision.
    for j, receiver in enumerate(RECEIVERS[:6]):
        name = receiver["label"]
        scale = float(receiver["volume_m3"]) / 1e6
        if crops is not None:
            z = np.load(crops / (name + ".npy"), mmap_mode="r")
        else:
            from sea_grid import grid

            z = np.stack(list(read_snapshots(runs / name, cut(*grid()[:2]), area > 0)))
        assert z.shape == (300, *area.shape)
        resp = wave[:, j]
        resp.fill(0)
        for row in range(0, len(area), 32):
            sl = slice(row, row + 32)
            u = (z[:, sl, :] * area[sl] / scale).reshape(len(z), -1)
            resp += u @ patches[:, sl, :].reshape(len(patches), -1).T
    with np.load(GREENS / "reciprocal.npz") as archive:
        ref = archive[label]
    print(label, "maximum error in raw reciprocal responses", abs(wave - ref).max(), flush=True)
    np.testing.assert_allclose(wave, ref, rtol=1e-7, atol=1e-8)
    return wave


def stats(x, y, eta, area, south, coef):
    water = volumes(eta, area, south)
    water.update(ridge_stats(x, y, eta, area, south))
    projected = bump_field(x, y, coef)
    water["projected_south_km3"] = volumes(projected, area, south)["south_up_km3"]
    return water


def rebuild(label, grid, runs, crops, tmp):
    p = planes(label)
    q = pd.concat([p.assign(rake=p.rake + r) for r in [-30, 30]], ignore_index=True)
    with np.load(GREENS / (label + ".npz")) as ref:
        for name, response in static_displacements(q).items():
            print(label, name, "maximum displacement error", abs(response - ref[name]).max())
            np.testing.assert_allclose(response, ref[name], rtol=1e-7, atol=1e-8)
    x, y, wet = cropbox()
    area, south = region(x, y, wet)
    ij = cut(grid.x, grid.y)
    np.testing.assert_array_equal(wet, grid.area[ij] > 0)
    w = []
    for suffix in ("", "_north"):
        fitted = get(label + suffix)
        w.append(np.r_[fitted.minus_m, fitted.plus_m])
    W = np.column_stack(w)
    fields = np.zeros((2, *wet.shape))
    coef = np.empty((186, len(q)))
    # A memory-mapped patch stack is needed only to repeat the receiver integrals.
    patches = None
    if runs is not None or crops is not None:
        patches = np.memmap(tmp / "patches.dat", dtype="f4", mode="w+", shape=(len(q), *wet.shape))
    for k, patch in q.iterrows():
        step = 1 / 100 if patch.depth_km < 12 else (1 / 65 if patch.depth_km < 28 else 1 / 35)
        east, north, up = source_splines(Mesh("unit", [patch.to_dict()]), np.ones(1), step)
        # Positive depth and positive uplift. Include horizontal motion over the slope.
        eta = up(grid.y, grid.x) + grid.hx * east(grid.y, grid.x) + grid.hy * north(grid.y, grid.x)
        coef[:, k], _ = grid.coefficients(eta)
        z = eta[ij].astype("f4")
        fields += W[k, :, None, None] * z
        if patches is not None:
            patches[k] = z
        if (k + 1) % 100 == 0:
            print(label, k + 1, "of", len(q), "fields", flush=True)
    with np.load(GREENS / (label + ".npz")) as archive:
        ref = archive["projection"]
    print(label, "maximum Gaussian coefficient error", abs(coef - ref).max())
    np.testing.assert_allclose(coef, ref, rtol=1e-7, atol=1e-8)
    rows = [
        dict(model=m, **stats(x, y, z, area, south, coef @ v))
        for m, z, v in zip(("joint", "joint_north"), fields, w)
    ]
    values = pd.DataFrame(rows).set_index("model")
    ref = get(label + "_models").set_index("model")
    for name in values:
        if name.endswith("_km3"):
            np.testing.assert_allclose(
                values[name], ref.loc[values.index, name], rtol=1e-8, atol=1e-8
            )
    save(label + "_water", rows)
    print(values[["south_up_km3", "ridge_up_km3"]], flush=True)
    if patches is not None:
        return contract(label, patches, area, runs, crops)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    fields = parser.add_mutually_exclusive_group()
    fields.add_argument(
        "--runs", type=Path, help="reciprocal runs, in one subdirectory per receiver"
    )
    fields.add_argument(
        "--crops", type=Path, help="SD02 source rectangle, in one NPY stack per receiver"
    )
    args = parser.parse_args()
    grid = GaussianProjection(UNITS / "data/bathy.SD02.grd")
    raw = {}
    for label in ("double", "bend", "long"):
        with TemporaryDirectory() as tmp:
            waves = rebuild(label, grid, args.runs, args.crops, Path(tmp))
        if waves is not None:
            raw[label] = waves
    if raw:
        np.savez_compressed(RESULTS / "reciprocal.npz", **raw)


if __name__ == "__main__":
    main()
