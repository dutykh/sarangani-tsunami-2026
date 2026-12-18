# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Compare two elastic half-space solutions on the source and propagation grids."""
import argparse
import time
import numpy as np
from scipy.interpolate import RectBivariateSpline
from displacement import (CASES, DEG, LAT0, R, RUNS, BATHY, TT, Grid, compare, convention_checks,
                          dtt_grid, evaluate, fsp_compare, patches, rms, source,
                          smooth, triangles, water_terms, write_rows)


def check_filter():
    spacing, depth, wavelength = 500., 3000., 24000.
    distances = np.arange(385) * spacing
    x = 124. + distances / (R * DEG * np.cos(LAT0 * DEG))
    y = 4. + distances / (R * DEG)
    wave = np.broadcast_to(np.cos(2 * np.pi * distances / wavelength), (len(y), len(x)))
    gain = 1 / np.cosh(2 * np.pi * depth / wavelength)
    interior_error = np.max(abs((smooth(wave, x, y, depth) - gain * wave)[120:-120, 120:-120]))
    constant_error = np.max(abs(smooth(np.ones(wave.shape), x, y, depth) - 1))
    if max(interior_error, constant_error) > 1.e-8:
        raise ValueError('The finite-depth filter fails its analytic constant or sinusoidal test')
    write_rows(TT / 'kajiura_mode_check.csv', [dict(spacing_m=spacing, depth_m=depth,
        wavelength_m=wavelength, analytic_gain=gain, interior_wave_max_error=interior_error,
        constant_max_error=constant_error)])


def interpolation(case, key, source_raster, g, difference):
    """Check bilinear interpolation and quantify the effect of truncation."""
    remapped=source_raster.sample(g.y[:,None],g.x[None,:])
    inside=((g.x[None,:]>=source_raster.x[0]) & (g.x[None,:]<=source_raster.x[-1])
            & (g.y[:,None]>=source_raster.y[0]) & (g.y[:,None]<=source_raster.y[-1]))
    return dict(source=case,grid=key,nodes=g.z.size,inside_nodes=int(inside.sum()),
        outside_nodes=int((~inside).sum()),supplied_max_abs_outside_m=np.max(abs(g.z[~inside])),
        remapped_minus_supplied_rms_m=rms(remapped-g.z),
        remapped_minus_supplied_max_abs_m=np.max(abs(remapped-g.z)),
        elastic_minus_supplied_inside_rms_m=rms(difference[inside]),
        elastic_minus_supplied_outside_rms_m=rms(difference[~inside]),
        fraction_squared_difference_outside=np.sum(difference[~inside]**2)/np.sum(difference**2))

def lattice_axis(low, high, source_coordinates, refinement):
    first = max(low, np.floor(4 * (min(source_coordinates) - .65)) / 4)
    last = min(high, np.ceil(4 * (max(source_coordinates) + .65)) / 4)
    parts = []
    for a, b, spacing in [(low, first, .16), (first, last, .045), (last, high, .16)]:
        if b > a:
            n = int(np.ceil((b - a) / spacing)) * refinement
            parts.append(np.linspace(a, b, n + 1)[:-1])
    return np.r_[*parts, high]


def lattice_field(x, y, system, engine, previous=None):
    lon, lat = np.meshgrid(x, y)
    field = np.empty((*lon.shape, 3))
    need = np.ones(lon.shape, dtype=bool)
    if previous is not None:
        field[::2, ::2] = previous
        need[::2, ::2] = False
    field[need] = evaluate(lon[need], lat[need], system, engine)
    return field


def raster_fields(x, y, field, grids):
    fits = [RectBivariateSpline(y, x, component, kx=5, ky=5)
            for component in field.transpose(2, 0, 1)]
    return {key: np.stack([spline(g.y, g.x) for spline in fits], axis=-1)
            for key, g in grids.items()}


def check_nodes(grid, field, active_sources, seed, bathy):
    """Include coast and source extrema as well as independent samples across the raster."""
    rng = np.random.default_rng(seed)
    ny, nx = grid.z.shape
    counts = 640
    indices = list(rng.integers(0, nx * ny, counts))
    x = np.flatnonzero((grid.x >= min(active_sources[:, 0]) - .5)
                       & (grid.x <= max(active_sources[:, 0]) + .5))
    y = np.flatnonzero((grid.y >= min(active_sources[:, 1]) - .5)
                       & (grid.y <= max(active_sources[:, 1]) + .5))
    indices.extend(rng.choice(y, counts) * nx + rng.choice(x, counts))
    targets = [grid.z, *field.transpose(2, 0, 1), field[:, :, 2] - grid.z]
    if bathy is not None:
        hy = np.gradient(bathy, axis=0) / (np.deg2rad(grid.y[1] - grid.y[0]) * R)
        hx = np.gradient(bathy, axis=1) / (np.deg2rad(grid.x[1] - grid.x[0]) * R
                                           * np.cos(np.deg2rad(grid.y[:, None])))
        slope = hx * field[:, :, 0] + hy * field[:, :, 1]
        targets.extend([np.where(bathy > 0, slope, np.nan),
                        np.where((bathy > 0) & (np.hypot(hx, hy) <= 1/3), slope, np.nan)])
    for values in targets:
        indices.extend([np.nanargmax(values), np.nanargmin(values)])
    return np.unravel_index(np.unique(indices), grid.z.shape)


def run(case):
    tic = time.monotonic()
    model = source(case)
    active = model[model[:, 9] != 0]
    rectangular = patches(model)
    triangular = triangles(*rectangular)
    grids = {'dtt3': dtt_grid(case)}
    for key in ['SD01', 'SD02']:
        grids[key] = Grid.read(RUNS / case / 'disp.multrupt' / f'disp.{key}.000.grd')
    outer = grids['SD01']
    terrain = Grid.read(BATHY / 'bathy.SD02.grd')
    coarse_field = None
    coarse_grids = None
    checks = {}
    for refinement in [1, 2, 4, 8]:
        x = lattice_axis(outer.x[0], outer.x[-1], active[:, 0], refinement)
        y = lattice_axis(outer.y[0], outer.y[-1], active[:, 1], refinement)
        rectangular_field = lattice_field(x, y, rectangular, 'pyrocko', previous=coarse_field)
        calculated = raster_fields(x, y, rectangular_field, grids)
        if coarse_grids is not None:
            differences = {key: np.max(np.abs(values - coarse_grids[key]), axis=(0, 1))
                           for key, values in calculated.items()}
            largest = max(max(v) for v in differences.values())
            if largest <= .0005:
                for seed, (key, grid) in enumerate(grids.items(), start=7082026):
                    field = calculated[key]
                    j, i = check_nodes(grid, field, active, seed, terrain.z if key == 'SD02' else None)
                    exact = evaluate(grid.x[i], grid.y[j], rectangular, 'pyrocko')
                    checks[key] = (j, i, exact, field[j, i] - exact)
                if max(np.max(np.abs(row[3])) for row in checks.values()) <= .00005:
                    break
        coarse_field, coarse_grids = rectangular_field, calculated
    else:
        raise ValueError(f'{case} exceeds the full-raster or direct-site interpolation tolerance')
    del coarse_grids, coarse_field
    triangular_field = lattice_field(x, y, triangular, 'cutde')
    node_difference = triangular_field - rectangular_field
    if np.max(np.abs(node_difference)) > 1.e-8:
        raise ValueError(f'{case} elastic solvers disagree on the evaluation lattice')
    # Spline evaluation is linear. Evaluate the solver difference directly to retain roundoff.
    solver_difference = raster_fields(x, y, node_difference, grids)
    records, validation, mapping = [], [], []
    for key, grid in grids.items():
        field = calculated[key]
        j, i, exact_rect, error = checks[key]
        exact_tri = evaluate(grid.x[i], grid.y[j], triangular, 'cutde')
        if np.max(np.abs(exact_tri - exact_rect)) > 1.e-8:
            raise ValueError(f'{case}/{key} elastic solvers disagree at independent native nodes')
        for k, component in enumerate(['east', 'north', 'up']):
            validation.append(dict(source=case, grid=key, component=component,
                raster_nodes=grid.z.size, evaluation_nodes=len(x)*len(y), direct_test_nodes=len(j),
                full_raster_refinement_max_m=differences[key][k],
                interpolated_minus_direct_max_abs_m=np.max(np.abs(error[:, k])),
                interpolated_minus_direct_rms_m=rms(error[:, k]),
                two_solvers_all_evaluation_nodes_max_abs_m=np.max(np.abs(node_difference[:, :, k])),
                two_solvers_direct_test_max_abs_m=np.max(np.abs(exact_tri[:, k]-exact_rect[:, k])),
                two_solvers_full_raster_max_abs_m=np.max(np.abs(solver_difference[key][:, :, k]))))
        records.append(compare(dict(source=case, grid=key, component='up'), field[:, :, 2], grid.z))
        if key != 'dtt3':
            mapping.append(interpolation(case, key, grids['dtt3'], grid, field[:, :, 2] - grid.z))
    write_rows(TT / f'{case}_interpolation.csv', mapping)
    conventions, _, _ = convention_checks(case, model, grids['dtt3'])
    records.extend(fsp_compare(case, model))
    outer_bathy = Grid.read(BATHY / 'bathy.SD01.grd')
    water = water_terms(case, calculated['SD02'], grids['SD02'], outer, outer_bathy)
    write_rows(TT / f'{case}_displacements.csv', records)
    write_rows(TT / f'{case}_grid_validation.csv', validation)
    write_rows(TT / f'{case}_conventions.csv', conventions)
    write_rows(TT / f'{case}_water_terms.csv', water)

    print(f'{case}: {len(x)} by {len(y)} evaluation nodes, {time.monotonic()-tic:.1f} s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES)
    args = parser.parse_args()
    TT.mkdir(exist_ok=True, parents=True)
    check_filter()
    for selected in ([args.case] if args.case else CASES):
        run(selected)
