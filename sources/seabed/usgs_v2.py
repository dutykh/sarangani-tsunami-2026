# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Compute USGS v2 static vertical displacement on all six grids."""
from displacement import Grid
import argparse
import shutil
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file
from pyrocko.modelling import okada_ext

DEG = np.pi / 180.0
R_EARTH = 6371000.0
LON0, LAT0 = 125.05, 5.6
WINDOW = (123.4, 127.0, 3.6, 7.6)


def xy(lon, lat):
    return (lon - LON0) * R_EARTH * DEG * np.cos(LAT0 * DEG), (lat - LAT0) * R_EARTH * DEG


def read_fsp(path):
    """Subfault centres (lat, lon, depth in km), slip in m and rake in degrees; 6 x 6 km on 357/51."""
    d = np.loadtxt(path, comments="%")
    lat, lon, _, _, depth, slip, rake = d[:, :7].T
    return lat, lon, depth, slip, rake


def okada_system(lat, lon, depth, slip, rake, strike=357.0, dip=51.0, length=6.0, width=6.0):
    e, n = xy(lon, lat)
    half_l, half_w = 500.0 * length, 500.0 * width
    k = len(lat)
    geom = np.column_stack([
        n, e, depth * 1000.0, np.full(k, strike), np.full(k, dip),
        np.full(k, -half_l), np.full(k, half_l), np.full(k, -half_w), np.full(k, half_w),
    ])
    disl = np.column_stack([slip * np.cos(rake * DEG), slip * np.sin(rake * DEG), np.zeros(k)])
    use = slip > 0
    return np.ascontiguousarray(geom[use]), np.ascontiguousarray(disl[use])


def uplift(system, lon, lat, nthreads=1):
    """Vertical displacement (positive up) at the points (lon, lat) on the free surface."""
    e, n = xy(lon, lat)
    recv = np.ascontiguousarray(np.column_stack([n, e, np.zeros_like(e)]))
    out = np.zeros(len(e))
    for chunk in np.array_split(np.arange(len(e)), max(1, len(e) // 200000)):
        v = okada_ext.okada(
            system[0], system[1], recv[chunk], 30e9, 30e9,
            nthreads=nthreads, rotate_sdn=0, stack_sources=1,
        )
        out[chunk] = -v[:, 2]
    return out


def grid_nodes(path):
    with netcdf_file(path, mmap=False) as nc:
        x0, x1 = nc.variables["x_range"][:]
        y0, y1 = nc.variables["y_range"][:]
        nx, ny = nc.variables["dimension"][:]
        assert int(nc.variables["z"].node_offset) == 0
    return np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)


def write_like(template, path, z):
    shutil.copyfile(template, path)
    with netcdf_file(path, "a", mmap=False) as nc:
        nc.title = b"USGS FFM v2 (us7000srb1_2), vertical static seabed displacement, m, positive up"
        native = np.asarray(z[::-1], dtype=np.float32).ravel()
        nc.variables["z"][:] = native
        nc.variables["z_range"][:] = [float(native.min()), float(native.max())]



def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=root / 'results' / 'USGS_v2' / 'disp.multrupt')
    p.add_argument('--grid', type=int, choices=range(1, 7), help='Recompute just one nest')
    args = p.parse_args()
    source = root / 'early' / 'USGS_v2'
    case = args.out
    if (case.resolve() == (source / "disp.multrupt").resolve()
            or (root / "early").resolve() in case.resolve().parents):
        p.error("Use a separate output directory to preserve the recorded grids.")
    case.mkdir(parents=True, exist_ok=True)
    system = okada_system(*read_fsp(source / 'complete_inversion.fsp'))
    for k in ([args.grid] if args.grid else range(1, 7)):
        name = f"SD0{k}"
        tmpl = root / 'early' / 'USGS_v1' / 'disp.multrupt' / f'disp.{name}.000.grd'
        x, y = grid_nodes(tmpl)
        z = np.zeros((len(y), len(x)))
        ix = (x >= WINDOW[0]) & (x <= WINDOW[1])
        iy = (y >= WINDOW[2]) & (y <= WINDOW[3])
        if ix.any() and iy.any():
            X, Y = np.meshgrid(x[ix], y[iy])
            z[np.ix_(iy, ix)] = uplift(system, X.ravel(), Y.ravel()).reshape(X.shape)
        write_like(tmpl, case / f"disp.{name}.000.grd", z)
        print(f"{name}: {len(x)} x {len(y)} nodes, uplift {z.min():+.3f} to {z.max():+.3f} m")

        reference = Grid.read(source / "disp.multrupt" / f"disp.{name}.000.grd").z
        error = np.max(abs(z.astype('f4') - reference))
        print(f'{name}: largest difference after float32 storage {error:.6g} m', flush=True)
        if error > 1.e-6:
            raise ValueError(f'{name} disagrees with the recorded uplift')
    data = np.loadtxt(source / 'surface_deformation.disp')
    up = uplift(system, data[:, 0], data[:, 1])
    print(f'RMS against USGS vertical displacements {np.mean((up-data[:,5])**2)**.5*1000:.3f} mm')


if __name__ == '__main__':
    main()
