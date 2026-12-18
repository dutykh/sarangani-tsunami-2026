#!/usr/bin/env python3
# Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public
# License, version 2.1; see LICENSE.
"""Block medians of the ascending Sentinel-1D interferogram (track 69, 4 to 16 June 2026, ASF HyP3 InSAR
GAMMA, 40 m pixels, UTM zone 51 N), in the format of data/sentinel1_ascending_T69_blocks.csv.

The conventions are those of HyP3: los_disp > 0 is motion towards the satellite, in m, and the unit vector
from the ground to the satellite has the elevation lv_theta (rad, from the horizontal, up > 0) and the
orientation lv_phi (rad, counter-clockwise from east), so that

    e = cos(theta) cos(phi),   n = cos(theta) sin(phi),   u = sin(theta).

Displacements are relative to the unwrapping reference point of HyP3 (6.9854 N, 125.2759 E for the product
of the article). The image is cut into square blocks of BLOCK_KM; a block is kept when at least MIN_FRAC of
its pixels have a coherence of COH_MIN or more and a valid value, and when its centre lies inside BOX.

    python3 sentinel1_blocks.py [DIR]    DIR holds the unpacked HyP3 product, by default work/sentinel1

The environment variables BLOCK_KM (2), COH_MIN (0.3), MIN_FRAC (0.3) and BOX ("124.6,126.0,5.0,6.7") change
the defaults. The script reads the GeoTIFFs *_los_disp.tif, *_corr.tif, *_lv_theta.tif and *_lv_phi.tif,
writes results/sentinel1_ascending_T69_blocks.csv and compares it with the recorded table. A new HyP3 job
may choose another reference point, which shifts every block by the same amount: the comparison reports that
shift and the largest difference once it is removed.
"""
import csv
import glob
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
HERE = Path(__file__).resolve().parent
D = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "work" / "sentinel1"
RECORDED = HERE / "data" / "sentinel1_ascending_T69_blocks.csv"
OUT = HERE / "results" / "sentinel1_ascending_T69_blocks.csv"
COLUMNS = ["lon_deg", "lat_deg", "los_toward_m", "los_e", "los_n", "los_u", "n_pixels", "mad_m"]
BLK = float(os.environ.get("BLOCK_KM", 2)); CMIN = float(os.environ.get("COH_MIN", 0.3)); FMIN = float(os.environ.get("MIN_FRAC", 0.3))
X0, X1, Y0, Y1 = map(float, os.environ.get("BOX", "124.6,126.0,5.0,6.7").split(","))


def rd(tag):
    """A GeoTIFF of the product as an array, with its upper-left corner and pixel size in m."""
    found = sorted(glob.glob(str(D / "**" / f"*_{tag}.tif"), recursive=True))
    if not found:
        raise SystemExit(f"No file *_{tag}.tif under {D}")
    im = Image.open(found[0]); t = im.tag_v2
    a = np.array(im, dtype=np.float32); sx, sy = t[33550][:2]; x0, y0 = t[33922][3], t[33922][4]
    return a, x0, y0, sx, sy


def utm_inv(E, N, zone=51):
    """WGS84 UTM to longitude and latitude in degrees (Karney and Krueger series, sub-millimetre accuracy)."""
    a, f = 6378137.0, 1 / 298.257223563; k0 = 0.9996; n = f / (2 - f); A = a / (1 + n) * (1 + n**2 / 4 + n**4 / 64)
    b1, b2, b3 = n / 2 - 2 * n**2 / 3 + 37 * n**3 / 96, n**2 / 48 + n**3 / 15, 17 * n**3 / 480
    d1, d2, d3 = 2 * n - 2 * n**2 / 3 - 2 * n**3, 7 * n**2 / 3 - 8 * n**3 / 5, 56 * n**3 / 15
    xi = N / (k0 * A); eta = (E - 500000) / (k0 * A)
    xp = xi - sum(b * np.sin(2 * j * xi) * np.cosh(2 * j * eta) for j, b in ((1, b1), (2, b2), (3, b3)))
    ep = eta - sum(b * np.cos(2 * j * xi) * np.sinh(2 * j * eta) for j, b in ((1, b1), (2, b2), (3, b3)))
    chi = np.arcsin(np.sin(xp) / np.cosh(ep)); lat = chi + sum(d * np.sin(2 * j * chi) for j, d in ((1, d1), (2, d2), (3, d3)))
    lon = np.radians((zone - 1) * 6 - 180 + 3) + np.arctan2(np.sinh(ep), np.cos(xp))
    return np.degrees(lon), np.degrees(lat)


def blocks():
    """The rows of the table: block centre, median displacement, median look vector, pixel count, spread."""
    los, x0, y0, sx, sy = rd("los_disp"); coh = rd("corr")[0]; th = rd("lv_theta")[0]; ph = rd("lv_phi")[0]
    ny, nx = los.shape
    valid = (coh >= CMIN) & np.isfinite(los) & (los != 0) & np.isfinite(th) & (th != 0)
    bp = int(round(BLK * 1000 / sx)); rows = []
    for i in range(0, ny - bp + 1, bp):
        for j in range(0, nx - bp + 1, bp):
            v = valid[i:i + bp, j:j + bp]
            if v.mean() < FMIN:
                continue
            E = x0 + (j + bp / 2) * sx; N = y0 - (i + bp / 2) * sy; lo, la = utm_inv(np.array(E), np.array(N))
            if not (X0 <= lo <= X1 and Y0 <= la <= Y1):
                continue
            L = los[i:i + bp, j:j + bp][v]; T = th[i:i + bp, j:j + bp][v]; P = ph[i:i + bp, j:j + bp][v]
            med = float(np.median(L)); mad = float(np.median(np.abs(L - med)))
            t, p = float(np.median(T)), float(np.median(P))
            rows.append([f"{float(lo):.4f}", f"{float(la):.4f}", f"{med:.4f}", f"{math.cos(t) * math.cos(p):.4f}",
                         f"{math.cos(t) * math.sin(p):.4f}", f"{math.sin(t):.4f}", int(v.sum()), f"{mad:.4f}"])
    return rows


def compare(rows):
    """Compare the new blocks with the recorded table, block by block at the same centres."""
    with open(RECORDED, newline="") as fh:
        recorded = {(r["lon_deg"], r["lat_deg"]): float(r["los_toward_m"]) for r in csv.DictReader(fh)}
    new = {(r[0], r[1]): float(r[2]) for r in rows}
    common = sorted(set(recorded) & set(new))
    print(f"{len(new)} blocks computed, {len(recorded)} recorded, {len(common)} at the same centres")
    if common:
        diff = np.array([new[k] - recorded[k] for k in common])
        shift = float(np.median(diff))
        print(f"Common shift {shift:+.4f} m (a change of reference point); "
              f"largest difference once it is removed {float(np.abs(diff - shift).max()):.4f} m")


if __name__ == "__main__":
    rows = blocks()
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    A = np.array([[float(r[2]), float(r[5])] for r in rows])
    print(f"{len(rows)} blocks of {BLK:g} km in {OUT.relative_to(HERE)}; displacement towards the satellite "
          f"{A[:, 0].min():.3f} to {A[:, 0].max():.3f} m; incidence {np.degrees(np.arccos(A[:, 1])).min():.1f} "
          f"to {np.degrees(np.arccos(A[:, 1])).max():.1f} degrees")
    compare(rows)
