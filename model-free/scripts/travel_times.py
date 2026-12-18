# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Spherical long-wave first arrivals; unsigned integer archives store seconds, 65535 = dry/unreachable."""

import ctypes
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    ARR,
    G,
    HUMPS,
    MODELS,
    RIDGE_POINTS,
    ROOT,
    TAB,
    WORK,
    distance,
    globe,
    interp,
    np,
    oceanmask,
    rows,
    snap,
    station_list,
    uplift,
    writecsv,
)

LIB = WORK / "march.so"
SOURCE = ROOT / "scripts" / "march.cpp"


def marcher():
    if not LIB.exists() or SOURCE.stat().st_mtime > LIB.stat().st_mtime:
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", str(SOURCE), "-o", str(LIB)], check=True
        )
    fn = ctypes.CDLL(str(LIB)).march
    fl = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    it = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    fn.argtypes = [
        fl,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        it,
        ctypes.c_int,
        fl,
    ]
    fn.restype = ctypes.c_int

    def solve(h, y, step, seeds):
        h = np.require(h, dtype=np.float32, requirements="C")
        seeds = np.asarray(seeds, np.int32)
        t = np.empty_like(h)
        n = fn(h, *h.shape, float(y), float(step), seeds, len(seeds), t)
        if n <= 0:
            raise ValueError("dry/invalid seeds")
        return t

    return solve


def pack(path, a):
    out = np.full(a.shape, 65535, np.uint16)
    wet = np.isfinite(a)
    if np.any(a[wet] >= 65534.5):
        raise ValueError("increase encoding range")
    out[wet] = np.rint(a[wet]).astype(np.uint16)
    np.save(path, out)


def unpack(p):
    a = np.load(p, mmap_mode="r")
    val = np.asarray(a, dtype=np.float32) / 60
    val[a == 65535] = np.nan
    return val


def tests(solver):
    records = []
    for step in (1 / 60, 1 / 120, 1 / 240):
        n = round(2 / step) + 1
        lat = 30 + (np.arange(n) - n // 2) * step
        lon = (np.arange(n) - n // 2) * step
        h = np.full((n, n), 1000.0, np.float32)
        k = n // 2
        hin = h.copy()
        t = solver(h, lat[0], step, [k * n + k])
        exact = distance(lon[None, :], lat[:, None], 0, 30) / np.sqrt(G * 1000)
        ring = (exact > 400) & (exact < 900)
        e = t - exact
        hin[:, k + 4] = 0
        other = solver(hin, lat[0], step, [k * n + k])
        assert np.isinf(other[:, k + 5 :]).all() and t[k, k] == 0
        records.append(
            dict(
                step_arcsec=step * 3600,
                depth_m=1000,
                median_abs_s=np.median(abs(e[ring])),
                p95_abs_s=np.percentile(abs(e[ring]), 95),
                max_abs_s=np.max(abs(e[ring])),
                meridian_max_s=np.max(abs(e[:, k])),
                land_barrier_pass=True,
            )
        )
    assert records[-1]["p95_abs_s"] < 0.6 * records[0]["p95_abs_s"]
    writecsv(TAB / "march_constant_depth.csv", records)


def primary():
    x, y, z = globe()
    return x, y, np.ascontiguousarray(-z, dtype=np.float32)


def stations(solver):
    x, y, h = primary()
    mask = oceanmask(h)
    records = []
    out = ARR / "station_seconds"
    out.mkdir(exist_ok=True)
    for key, (name, lon, lat, country, agency, provenance) in station_list().items():
        inside = x[0] <= lon <= x[-1] and y[0] <= lat <= y[-1]
        if not inside:
            continue
        xx, yy = x, y
        jj, ii, d = snap((xx, yy, h), mask, lon, lat, (5, 15) if key == "davo" else None)
        records.append(
            dict(
                key=key,
                name=name,
                reported_lon=lon,
                reported_lat=lat,
                country=country,
                position_source=provenance,
                wet_lon=xx[ii],
                wet_lat=yy[jj],
                depth_m=h[jj, ii],
                offset_km=d,
                listed_arrival_min=agency,
            )
        )
        path = out / (key + ".npy")
        t = solver(h, yy[0], 1 / 240, [jj * len(xx) + ii])
        pack(path, t)
        del t
        print("station", key, "shift km", d, flush=True)
    writecsv(TAB / "stations_regional.csv", records)


def forward(solver):
    x, y, h = primary()
    mask = oceanmask(h)
    step = 1 / 240
    out = ARR / "source_seconds"
    out.mkdir(exist_ok=True)
    info = []
    seeds = {}
    for name, (lon, lat) in (HUMPS | RIDGE_POINTS).items():
        jj, ii, dk = snap((x, y, h), mask, lon, lat)
        seeds[name] = [jj * len(x) + ii]
        info.append(
            dict(source=name, lon=x[ii], lat=y[jj], depth_m=h[jj, ii], n_cells=1, threshold_m=0.0)
        )
    for name in MODELS:
        raw = uplift(name)
        xc = (x >= 124) & (x <= 126.5)
        yc = (y >= 4.2) & (y <= 6.7)
        i = np.flatnonzero(xc)
        j = np.flatnonzero(yc)
        a = interp(raw, x[xc][None, :], y[yc][:, None])
        a[~mask[np.ix_(yc, xc)]] = np.nan
        j0, i0 = np.unravel_index(np.nanargmax(a), a.shape)
        for fraction in (0.1, 0.5, 0.9):
            threshold = fraction * np.nanmax(a)
            js, is_ = np.nonzero(a >= threshold)
            key = f"{name}_p{int(100 * fraction)}"
            seeds[key] = (j[js] * len(x) + i[is_]).astype(np.int32)
            info.append(
                dict(
                    source=key,
                    lon=x[i[i0]],
                    lat=y[j[j0]],
                    depth_m=h[j[j0], i[i0]],
                    n_cells=len(js),
                    threshold_m=round(threshold, 6),
                )
            )
    writecsv(TAB / "source_definitions.csv", info)
    sites = rows(TAB / "stations_regional.csv")
    table = []
    for name, seed in seeds.items():
        path = out / (name + ".npy")
        t = solver(h, y[0], step, seed)
        pack(path, t)
        del t
        t = np.load(path, mmap_mode="r")
        for s in sites:
            i = round((float(s["wet_lon"]) - x[0]) / step)
            j = round((float(s["wet_lat"]) - y[0]) / step)
            value = int(t[j, i])
            table.append(
                dict(
                    source=name, station=s["key"], minutes=round(value / 60, 3) if value < 65535 else ""
                )
            )
        print("source", name, flush=True)
    writecsv(TAB / "forward_minutes.csv", table)


if __name__ == "__main__":
    fn = marcher()
    for task in sys.argv[1:] or ["test", "regional", "forward"]:
        if task == "test":
            tests(fn)
        elif task == "regional":
            stations(fn)
        elif task == "forward":
            forward(fn)
        else:
            raise SystemExit(f"Unknown stage {task}")
