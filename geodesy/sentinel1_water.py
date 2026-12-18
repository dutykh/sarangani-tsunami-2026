# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public
# License, version 2.1; see LICENSE.
"""The fraction of each 2 km block of the Sentinel-1D table that lies below sea level.

The coherence threshold of the table (at least 30 per cent of the pixels with a coherence of 0.3 or more)
lets some pixels over water through, since the coherence of HyP3 is estimated on the filtered phase; a block
that lies mostly over water carries no displacement of the ground. The fraction is the share of the nodes of
the depth grids of the tsunami model, inside the square of 2 km around the centre of the block, that lie
below sea level: SD06 and SD05 (5 arcsec) where they cover the block, SD02 (15 arcsec) elsewhere.

    python3 sentinel1_water.py      needs the depth grids of ../model/grids from the Zenodo archive

The script writes results/sentinel1_blocks_water.csv and compares it with data/sentinel1_blocks_water.csv.
"""
import numpy as np
import pandas as pd

from records import DATA, RESULTS, ROOT
from wet_mask import grd

GRIDS = ("SD06", "SD05", "SD02")
HALF = 0.009  # half the side of a block in degrees, about 1 km


def fractions(table):
    """Share of the depth-grid nodes below sea level in the square of each block, from the finest grid covering it."""
    grids = [grd(ROOT.parent / "model" / "grids" / f"bathy.{name}.grd") for name in GRIDS]
    out = []
    for lon, lat in zip(table.lon_deg, table.lat_deg):
        for x, y, depth in grids:
            if x[0] <= lon - HALF and lon + HALF <= x[-1] and y[0] <= lat - HALF and lat + HALF <= y[-1]:
                cols = (x >= lon - HALF) & (x <= lon + HALF)
                rows = (y >= lat - HALF) & (y <= lat + HALF)
                out.append(float((depth[np.ix_(rows, cols)] > 0).mean()))
                break
        else:
            raise SystemExit(f"No depth grid covers the block centred at {lon} E, {lat} N")
    return np.array(out)


def main():
    table = pd.read_csv(DATA / "sentinel1_ascending_T69_blocks.csv")
    result = pd.DataFrame({"lon_deg": table.lon_deg, "lat_deg": table.lat_deg,
                           "water_fraction": np.round(fractions(table), 4)})
    RESULTS.mkdir(exist_ok=True)
    result.to_csv(RESULTS / "sentinel1_blocks_water.csv", index=False, float_format="%.4f")
    recorded = DATA / "sentinel1_blocks_water.csv"
    for share in (0.25, 0.5, 1.0):
        print(f"{int((result.water_fraction >= share).sum())} blocks lie at least {share:.0%} below sea level")
    if recorded.exists():
        ref = pd.read_csv(recorded)
        largest = float(np.abs(ref.water_fraction.to_numpy() - result.water_fraction.to_numpy()).max())
        print(f"Largest difference from the recorded fractions {largest:g}")


if __name__ == "__main__":
    main()
