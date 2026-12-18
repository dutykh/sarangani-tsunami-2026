# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Extract the wet mask used to synthesise and integrate the initial sea surface."""

from scipy.io import netcdf_file
from records import ROOT, RESULTS, DATA
import numpy as np


def grd(path):
    with netcdf_file(path, mmap=False) as f:
        v = f.variables
        nx, ny = map(int, v["dimension"][:])
        x = np.linspace(*v["x_range"][:], nx)
        y = np.linspace(*v["y_range"][:], ny)
        zv = v["z"]
        z = np.asarray(zv[:], dtype=np.float64).reshape(ny, nx)[::-1]
        return x, y, z * float(zv.scale_factor) + float(zv.add_offset)


def main():
    lon, lat, h = grd(ROOT.parent / "unit-sources/data/bathy.SD02.grd")
    wet = h > 0
    RESULTS.mkdir(exist_ok=True)
    np.savez_compressed(RESULTS / "ocean.npz", lon=lon, lat=lat, wet=wet)
    with np.load(DATA / "ocean.npz") as ref:
        for name, val in [("lon", lon), ("lat", lat), ("wet", wet)]:
            np.testing.assert_array_equal(ref[name], val)
    print(wet.sum(), "wet nodes")


if __name__ == "__main__":
    main()
