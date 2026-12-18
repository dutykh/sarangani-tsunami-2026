#!/usr/bin/env python3
# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public
# License, version 2.1; see LICENSE.
"""The numbers of the article on the ascending Sentinel-1D interferogram, from its 2 km block medians.

The table data/sentinel1_ascending_T69_blocks.csv keeps the blocks where at least 30 per cent of the pixels
are coherent. That threshold lets some pixels over water through, so the share of each block below sea level
in the depth grids of the tsunami model, recorded in data/sentinel1_blocks_water.csv by sentinel1_water.py,
separates the land blocks (less than a quarter below sea level) from the others. The script prints where the
blocks lie, the displacement towards the satellite around General Santos and Glan, and the few blocks left
at the tip of the peninsula, south of 5.6 N, where the L-band interferograms of ALOS-2 and ALOS-4 measure
more than a metre. Displacements are relative to the reference point of HyP3, 6.9854 N, 125.2759 E.

    python3 sentinel1_summary.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TABLE = HERE / "data" / "sentinel1_ascending_T69_blocks.csv"
WATER = HERE / "data" / "sentinel1_blocks_water.csv"
PLACES = {"General Santos": (125.17, 6.10), "Glan": (125.20, 5.83)}  # as in data/locations.csv and the gauges
RADIUS_KM = 20.0
LAND = 0.25  # largest share of a land block below sea level
TIP_LAT = 5.6


def within(d, lon0, lat0, km):
    """The blocks whose centres lie within km of the point (lon0, lat0), on a local flat projection."""
    dx = (d.lon_deg - lon0) * 111.32 * np.cos(np.radians(lat0))
    dy = (d.lat_deg - lat0) * 110.57
    return d[np.hypot(dx, dy) <= km]


def span(cm):
    """Range and median of a set of displacements in cm."""
    return f"{cm.min():.1f} to {cm.max():.1f} cm, median {cm.median():.1f} cm"


def main():
    d = pd.read_csv(TABLE)
    water = pd.read_csv(WATER)
    if not (np.array_equal(water.lon_deg, d.lon_deg) and np.array_equal(water.lat_deg, d.lat_deg)):
        raise SystemExit("The two tables do not list the same blocks in the same order")
    d["water"] = water.water_fraction
    d["cm"] = 100 * d.los_toward_m
    land = d[d.water < LAND]
    incidence = np.degrees(np.arccos(d.los_u))
    print(f"{len(d)} blocks of 2 km between {d.lon_deg.min():.2f} and {d.lon_deg.max():.2f} E, "
          f"{d.lat_deg.min():.2f} and {d.lat_deg.max():.2f} N; {int((d.lat_deg >= 5.8).sum())} lie north of 5.8 N")
    print(f"Coherent pixels per block {d.n_pixels.min()} to {d.n_pixels.max()} of 2500; "
          f"incidence {incidence.min():.1f} to {incidence.max():.1f} degrees")
    print(f"Below sea level: {int((d.water >= 0.25).sum())} blocks for at least a quarter, "
          f"{int((d.water >= 0.5).sum())} for at least half, {int((d.water >= 1).sum())} entirely")
    print(f"All {len(d)} blocks: {span(d.cm)}; the {len(land)} land blocks: {span(land.cm)}")
    for name, (lon0, lat0) in PLACES.items():
        near, near_land = within(d, lon0, lat0, RADIUS_KM), within(land, lon0, lat0, RADIUS_KM)
        print(f"Within {RADIUS_KM:g} km of {name}: {len(near)} blocks, {span(near.cm)}; "
              f"{len(near_land)} land blocks, {span(near_land.cm)}")
    tip = d[d.lat_deg < TIP_LAT].sort_values("lat_deg")
    print(f"South of {TIP_LAT} N, {len(tip)} blocks:")
    for row in tip.itertuples():
        kind = "land" if row.water < LAND else f"{row.water:.0%} below sea level"
        print(f"  {row.lon_deg:.3f} E, {row.lat_deg:.3f} N: {row.cm:.1f} cm ({kind})")


if __name__ == "__main__":
    main()
