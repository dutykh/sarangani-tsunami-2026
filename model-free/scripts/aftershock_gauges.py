# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Independent 2 hour regional propagation for the three nominal aftershocks at 45 and 90 arcseconds."""

import ctypes, subprocess, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARR, BASE, G, R, ROOT, TAB, WORK, gmtgrid, json, np, oceanmask, rows, snap, writecsv
from aftershocks import deformation


def main():
    lib = WORK / "afterwave.so"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(ROOT / "scripts/aftershock_waves.cpp"),
            "-o",
            str(lib),
        ],
        check=True,
    )
    fn = ctypes.CDLL(str(lib)).propagate
    fl = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    ii = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    fn.argtypes = [
        fl,
        fl,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ii,
        ctypes.c_int,
        fl,
    ]
    fn.restype = None
    x0, y0, h0 = gmtgrid(BASE / "bathy.SD01.grd")
    sites = {
        r["key"]: r
        for r in rows(ROOT / "data/jagurs_stations.csv")
        if not r["key"].startswith("ridge_")
    }
    props = json.loads((ROOT / "data/aftershocks.json").read_text())["features"]
    result = []
    for spacing, dt in [(90, 5.0), (45, 2.5)]:
        every = spacing // 45
        x = x0[::every]
        y = y0[::every]
        h = np.ascontiguousarray(h0[::every, ::every])
        step = x[1] - x[0]
        assert (
            dt
            * np.sqrt(G * h.max())
            * np.sqrt(
                (R * np.deg2rad(step)) ** -2
                + (R * np.deg2rad(step) * np.cos(np.deg2rad(y.max()))) ** -2
            )
            < 1.0
        )
        mask = oceanmask(h)
        seeds = []
        positions = {}
        for key, s in sites.items():
            j, i, d = snap(
                (x, y, h),
                mask,
                float(s["requested_lon"]),
                float(s["requested_lat"]),
                (5, 15) if key == "davo" else None,
            )
            seeds.append(j * len(x) + i)
            positions[key] = (x[i], y[j], h[j, i], d)
        for key in ("us7000srbe", "us7000src3", "us7000srcg"):
            event = next(f for f in props if f["id"] == key)
            lon, lat, depth = event["geometry"]["coordinates"]
            mag = event["properties"]["mag"]
            init = np.zeros_like(h)
            for j in range(0, len(y), 55):
                X, Y = np.meshgrid(x, y[j : j + 55])
                init[j : j + 55] = deformation(X, Y, mag, depth, lon, lat, (160.6, 44.6, 76.8))[0]
            init[~mask] = 0
            nt = round(7200 / dt)
            stride = round(30 / dt)
            out = np.zeros((nt // stride + 1, len(seeds)), np.float32)
            fn(
                h,
                init,
                *h.shape,
                y[0],
                step,
                dt,
                nt,
                stride,
                np.array(seeds, np.int32),
                len(seeds),
                out,
            )
            if not np.isfinite(out).all():
                raise ValueError("nonfinite wave")
            t = np.arange(len(out)) * 0.5
            np.savetxt(
                ARR / f"aftershock_{key}_{spacing}s.csv",
                np.column_stack([t, out]),
                header="minutes_since_aftershock," + ",".join(sites),
                comments="",
                delimiter=",",
                fmt="%.8g",
            )
            for i, k in enumerate(sites):
                ll, la, dd, dist = positions[k]
                v = out[:, i] * 1000
                p = abs(v).argmax()
                result.append(
                    dict(
                        event=key,
                        grid_arcsec=spacing,
                        gauge=k,
                        lon=ll,
                        lat=la,
                        depth_m=dd,
                        offset_km=dist,
                        peak_abs_mm=abs(v[p]),
                        peak_min=t[p],
                        first_level_mm=v[0],
                    )
                )
            print(key, spacing, "arcsec", flush=True)
    writecsv(TAB / "aftershock_gauges.csv", result)


if __name__ == "__main__":
    main()
