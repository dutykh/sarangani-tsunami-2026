# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Elastic half-space dislocations. Positive vertical values are up. Body-wave magnitude is a scenario for Mw."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARR, R, ROOT, TAB, globe, interp, json, np, writecsv

from pyrocko.modelling import okada_ext
from datetime import datetime, timezone


def deformation(lon, lat, mag, depth, lon0, lat0, plane, mu=30e9, scale=1.0):
    # A self-similar 4:3 rectangle has length 16 km at Mw 6.5; slip follows from moment.
    M0 = 10.0 ** (1.5 * mag + 9.1)
    L = 16e3 * 10.0 ** (0.5 * (mag - 6.5)) * scale
    width = 0.75 * L
    slip = M0 / (mu * L * width)
    strike, dip, rake = plane
    lrad = np.pi / 180
    e = R * lrad * (lon - lon0) * np.cos(lat0 * lrad)
    n = R * lrad * (lat - lat0)
    recv = np.ascontiguousarray(np.c_[n.ravel(), e.ravel(), np.zeros(n.size)], dtype=float)
    geom = np.array([[0.0, 0.0, depth * 1000.0, strike, dip, -L / 2, L / 2, -width / 2, width / 2]])
    dis = np.array([[np.cos(rake * lrad) * slip, np.sin(rake * lrad) * slip, 0.0]])
    # Pyrocko uses north, east, down for receivers and displacement.
    out = okada_ext.okada(geom, dis, recv, mu, mu, nthreads=1)[:, :3]
    return -out[:, 2].reshape(n.shape), L, width, slip, M0


def main():
    x = np.arange(123.7, 126.8201, 0.0125)
    y = np.arange(4.15, 7.0001, 0.0125)
    X, Y = np.meshgrid(x, y)
    xa, ya, elevation = globe()
    water = interp((xa, ya, elevation), X, Y) < 0
    props = json.loads((ROOT / "data/aftershocks.json").read_text())["features"]
    chosen = ("us7000srbe", "us7000src3", "us7000srcg")
    models = [
        ("west", (160.6, 44.6, 76.8), 1.0, 30e9),
        ("east", (358.9, 46.9, 102.7), 1.0, 30e9),
        ("small_patch", (160.6, 44.6, 76.8), 0.6, 30e9),
        ("large_patch", (160.6, 44.6, 76.8), 1.5, 30e9),
        ("rigid_45GPa", (160.6, 44.6, 76.8), 1.0, 45e9),
    ]
    allrows = []
    fields = {}

    for key in chosen:
        event = next(f for f in props if f["id"] == key)
        ex, ey, depth = event["geometry"]["coordinates"]
        mag = event["properties"]["mag"]
        t = datetime.fromtimestamp(event["properties"]["time"] / 1000, timezone.utc).isoformat()
        for label, plane, scale, mu in models:
            u, l, w, d, m0 = deformation(X, Y, mag, depth, ex, ey, plane, mu, scale)
            ocean = np.where(water, u, np.nan)
            ij = np.unravel_index(np.nanargmax(ocean), ocean.shape)
            allrows.append(
                dict(
                    event=key,
                    origin_utc=t,
                    mb=mag,
                    hypocentre_lon=ex,
                    hypocentre_lat=ey,
                    depth_km=depth,
                    case=label,
                    strike=plane[0],
                    dip=plane[1],
                    rake=plane[2],
                    mu_GPa=mu / 1e9,
                    length_km=l / 1000,
                    width_km=w / 1000,
                    slip_m=d,
                    assumed_M0_Nm=m0,
                    wet_uplift_mm=1000 * np.nanmax(ocean),
                    wet_subsidence_mm=1000 * np.nanmin(ocean),
                    max_land_or_water_mm=1000 * float(u.max()),
                    peak_lon=x[ij[1]],
                    peak_lat=y[ij[0]],
                    positive_ocean_volume_km3=np.nansum(np.maximum(ocean, 0) * np.cos(np.deg2rad(Y)))
                    * (R * np.deg2rad(0.0125)) ** 2
                    / 1e9,
                )
            )
            if label == "west":
                fields[key] = ocean.astype(np.float32)
    writecsv(TAB / "aftershock_displacements.csv", allrows)
    np.savez_compressed(ARR / "aftershock_uplift_m.npz", lon=x, lat=y, **fields)
    print(*[r for r in allrows if r["case"] == "west"], sep="\n")


if __name__ == "__main__":
    main()
