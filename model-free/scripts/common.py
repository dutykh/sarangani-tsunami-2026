# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

import csv
import os
import json
from pathlib import Path
import numpy as np
from scipy.io import netcdf_file
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "model/grids"
OBS = ROOT.parent / "observations/data/comparison"
WORK = Path(os.environ.get("TRAVEL_WORK", ROOT / "work"))
TAB = WORK
ARR = WORK
WORK.mkdir(parents=True, exist_ok=True)
R = 6371000.0
G = 9.81
HUMPS = dict(
    ridge52=(125.6125, 5.2),
    ridge48=(125.6458333333, 4.8),
    balut=(125.35, 5.3),
    sarangani=(125.10, 5.7),
    kiamba=(124.6, 5.9),
    ridge47=(125.60, 4.7),
    ridge45=(125.7041666667, 4.5),
)
RIDGE_POINTS = dict(
    ridge45=HUMPS["ridge45"],
    ridge46=(125.6541666667, 4.6),
    ridge47=HUMPS["ridge47"],
    ridge48=HUMPS["ridge48"],
    ridge49=(125.6458333333, 4.9),
    ridge50=(125.5291666667, 5.0),
    ridge51=(125.5958333333, 5.1),
    ridge52=HUMPS["ridge52"],
    ridge53=(125.4708333333, 5.3),
)


def gmtgrid(p):
    with netcdf_file(p, "r", mmap=False) as f:
        v = f.variables
        nx, ny = map(int, v["dimension"][:])
        x = np.linspace(*v["x_range"][:], nx)
        y = np.linspace(*v["y_range"][:], ny)
        z = v["z"][:].reshape(ny, nx)[::-1].astype(np.float32)
    return x, y, z


def globe():
    z = np.load(ROOT.parent / "basins/data/gebco_15s.npy", mmap_mode="r")
    return 118 + (np.arange(z.shape[1]) + 0.5) / 240, -2 + (np.arange(z.shape[0]) + 0.5) / 240, z


def writecsv(path, rows):
    rows = list(rows)
    with Path(path).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def distance(x, y, lon, lat):
    l = np.deg2rad
    a = np.sin(l(y - lat) / 2) ** 2 + np.cos(l(y)) * np.cos(l(lat)) * np.sin(l(x - lon) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def oceanmask(h):
    ids, n = ndimage.label(h > 0)
    count = np.bincount(ids.ravel())
    return ids == np.argmax(count[1:]) + 1


def interp(grid, x, y):
    ax, ay, z = grid
    a, b = np.broadcast_arrays(x, y)
    return RegularGridInterpolator((ay, ax), z, bounds_error=False, fill_value=np.nan)((b, a))


def snap(grid, mask, lon, lat, depth_band=None):
    x, y, h = grid
    ix = int(np.argmin(abs(x - lon)))
    iy = int(np.argmin(abs(y - lat)))
    k = max(10, int(0.22 / min(x[1] - x[0], y[1] - y[0])))
    i = slice(max(0, ix - k), min(len(x), ix + k + 1))
    j = slice(max(0, iy - k), min(len(y), iy + k + 1))
    d = distance(x[None, i], y[j, None], lon, lat)
    ok = mask[j, i].copy()
    if depth_band:
        ok &= (h[j, i] >= depth_band[0]) & (h[j, i] <= depth_band[1])
    d[~ok] = np.inf
    if not np.isfinite(d).any():
        raise ValueError((lon, lat, depth_band))
    jj, ii = np.unravel_index(d.argmin(), d.shape)
    return j.start + jj, i.start + ii, round(d[jj, ii] / 1000, 4)


def station_list():
    # Resolve duplicate feeds to one physical instrument for travel-time fitting.
    ncei = json.loads((OBS / "ncei_event6173_runups.json").read_text())["items"]
    nkeys = [
        "MRTMI",
        "KMMSI",
        "TBSSI",
        "mala",
        "kame",
        "davo",
        "pago",
        "DART",
        "kiamba",
        "kalamansig",
        "maasim",
        "zamboanga",
        "mati",
        "tandag",
        "bitu",
        "tahuna",
        "loloda",
        "ulusiau",
        "melonguane",
        "paleleh",
        "sidupa",
        "ternate",
    ]
    expected = [
        "BERE BERE",
        "KEMA",
        "TALENGEN",
        "MALAKAL",
        "KAMESANG",
        "DAVAO",
        "PAGO",
        "D52405",
        "KIAMBA",
        "KALAMANSIG",
        "MAASIM",
        "ZAMBOANGA",
        "MATI",
        "TANDAG",
        "BITUNG",
        "TAHUNA",
        "KEDI",
        "SITARO",
        "MELONGUANE",
        "PALELEH",
        "TANJUNG",
        "TERNATE",
    ]
    records = {}
    for index, r in enumerate(ncei):
        if r["typeMeasurementId"] not in (2, 3):
            continue
        if index < len(nkeys):
            assert r["locationName"].startswith(expected[index])
            key = nkeys[index]
        else:
            key = r["locationName"].split(",")[0].lower().replace(" ", "_")
        t = (
            round((r["arrDay"] - 7) * 1440 + r["arrHour"] * 60 + r["arrMin"] - (23 * 60 + 37.7), 1)
            if "arrDay" in r
            else None
        )
        records[key] = [r["locationName"], r["longitude"], r["latitude"], r["country"], t, "NCEI"]
    for r in rows(OBS / "inventory.csv"):
        code = r["code"]
        if code in ("dgum", "dgum2"):
            continue
        if code not in records:
            records[code] = [r["name"], float(r["lon"]), float(r["lat"]), r["country"], None, "IOC"]
    records["glan"] = [
        "Glan offshore uplift site",
        125.20,
        5.829167,
        "PHILIPPINES",
        None,
        "uplift coordinates",
    ]
    return records


MODELS = ("USGS_v1", "KK_USGSGRID", "KK_BEST", "KK_S4")


def uplift(name):
    """Read the source crop with one neighbouring cell on all sides for bilinear interpolation."""
    with np.load(WORK / "uplift.npz") as a:
        return a["lon"], a["lat"], a[name]
