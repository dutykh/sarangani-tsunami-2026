#!/usr/bin/env python3
# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public
# License, version 2.1; see LICENSE.
"""The numbers of the article on the ascending Sentinel-1D interferogram, from its 2 km block medians.

The table data/sentinel1_ascending_T69_blocks.csv keeps the blocks where at least 30 per cent of the pixels
are coherent. The script prints where they lie, the displacement towards the satellite around General
Santos and Glan, and the few blocks left at the tip of the peninsula, south of 5.6 N, where the L-band
interferograms of ALOS-2 and ALOS-4 measure more than a metre. Displacements are relative to the reference
point of HyP3, 6.9854 N, 125.2759 E.

    python3 sentinel1_summary.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TABLE = HERE / "data" / "sentinel1_ascending_T69_blocks.csv"
PLACES = {"General Santos": (125.17, 6.10), "Glan": (125.20, 5.83)}  # as in data/locations.csv and the gauges
RADIUS_KM = 20.0
TIP_LAT = 5.6


def within(d, lon0, lat0, km):
    """The blocks whose centres lie within km of the point (lon0, lat0), on a local flat projection."""
    dx = (d.lon_deg - lon0) * 111.32 * np.cos(np.radians(lat0))
    dy = (d.lat_deg - lat0) * 110.57
    return d[np.hypot(dx, dy) <= km]


def main():
    d = pd.read_csv(TABLE)
    cm = 100 * d.los_toward_m
    incidence = np.degrees(np.arccos(d.los_u))
    print(f"{len(d)} blocks of 2 km between {d.lon_deg.min():.2f} and {d.lon_deg.max():.2f} E, "
          f"{d.lat_deg.min():.2f} and {d.lat_deg.max():.2f} N; {int((d.lat_deg >= 5.8).sum())} lie north of 5.8 N")
    print(f"Coherent pixels per block {d.n_pixels.min()} to {d.n_pixels.max()} of 2500; "
          f"incidence {incidence.min():.1f} to {incidence.max():.1f} degrees")
    print(f"Displacement towards the satellite {cm.min():.1f} to {cm.max():.1f} cm, median {cm.median():.1f} cm")
    for name, (lon0, lat0) in PLACES.items():
        s = 100 * within(d, lon0, lat0, RADIUS_KM).los_toward_m
        print(f"Within {RADIUS_KM:g} km of {name}: {len(s)} blocks, {s.min():.1f} to {s.max():.1f} cm, "
              f"median {s.median():.1f} cm")
    tip = d[d.lat_deg < TIP_LAT].sort_values("lat_deg")
    values = ", ".join(f"{100 * v:.1f}" for v in tip.los_toward_m)
    print(f"South of {TIP_LAT} N: {len(tip)} blocks, {values} cm, median {100 * tip.los_toward_m.median():.1f} cm")


if __name__ == "__main__":
    main()
