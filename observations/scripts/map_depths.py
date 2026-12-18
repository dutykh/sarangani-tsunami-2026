# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Extract the regional block means and native source elevations from the GEBCO mosaic."""

from pathlib import Path
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GEBCO = ROOT / "basins/data/gebco_15s.npy"
OUT = Path(os.environ.get("OBS_WORK", ROOT / "observations/work"))
EXTENT_A = (118.7, 135.0, -1.6, 14.0)
EXTENT_B = (123.95, 126.3, 3.38, 6.8)


def gebco(west, east, south, north, step=1):
    """Elevation (m, positive up) of the GEBCO 2025 mosaic, pixel centres 118 + (i + 1/2)/240 east and
    -2 + (j + 1/2)/240 north, rows from south to north; `step` > 1 takes block means."""
    z = np.load(GEBCO, mmap_mode="r")
    i0, i1 = int(np.floor((west - 118) * 240)), int(np.ceil((east - 118) * 240))
    j0, j1 = int(np.floor((south + 2) * 240)), int(np.ceil((north + 2) * 240))
    block = np.asarray(z[j0:j1, i0:i1], dtype=float)
    if step > 1:
        ny, nx = (block.shape[0] // step) * step, (block.shape[1] // step) * step
        block = block[:ny, :nx].reshape(ny // step, step, nx // step, step).mean(axis=(1, 3))
    lon = 118 + (i0 + (np.arange(block.shape[1]) + 0.5) * step) / 240
    lat = -2 + (j0 + (np.arange(block.shape[0]) + 0.5) * step) / 240
    return lon, lat, block


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    west, east, south, north = EXTENT_B
    for k, (x, y, z) in [
        ("region", gebco(*EXTENT_A, step=4)),
        ("source", gebco(west - 0.06, east + 0.06, south - 0.06, north + 0.06)),
    ]:
        np.savez_compressed(OUT / f"map_{k}.npz", lon=x, lat=y, elevation_m=z.astype(np.float32))


if __name__ == "__main__":
    main()
