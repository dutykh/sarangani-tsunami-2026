# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Distance to water at Kiamba and the single PHIVOLCS cell at Kalamansig."""

import csv
from pathlib import Path

import numpy as np

from nearfield import DATA, HERE, read_grid

ROOT = HERE.parent


def main():
    with (ROOT / "observations/data/field/tide_stations_agencies.csv").open() as f:
        sites = {r["station"]: (float(r["lon"]), float(r["lat"])) for r in csv.DictReader(f)
                 if r["agency"] == "PHIVOLCS"}
    x, y, h = read_grid(ROOT / "model/grids/bathy.SD06.grd")
    lon, lat = sites["Kiamba"]
    distance = np.hypot((x - lon) * np.cos(np.radians(lat)), y[:, None] - lat) * 111.195
    wet_km = distance[h > 0].min()
    lon, lat = sites["Kalamansig"]
    i, j = np.argmin(abs(x - lon)), np.argmin(abs(y - lat))
    if h[j, i] <= 0:
        raise ValueError("The Kalamansig sampling point must be wet")
    path = HERE / "results/locations.csv"
    path.parent.mkdir(exist_ok=True)
    with (DATA / "sources.csv").open() as f, path.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["model", "kiamba_nearest_wet_km", "kalamansig_lon_deg", "kalamansig_lat_deg",
                         "depth_m", "kalamansig_max_m"])
        for row in csv.DictReader(f):
            case = row["directory"]
            z = read_grid(DATA / "maxima" / case / "SD06.zmax.grd")[2]
            writer.writerow([case, wet_km, x[i], y[j], h[j, i], z[j, i]])


if __name__ == "__main__":
    main()
