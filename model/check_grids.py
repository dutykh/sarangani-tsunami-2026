# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Check grid registration, gauge positions, depth corrections and Talengen connectivity."""
import csv
from pathlib import Path
import tempfile

import numpy as np
from scipy.io import netcdf_file
from scipy.ndimage import label

from build_case import HERE, CASES, FINAL, build, displacement

GAUGES = HERE / "gauges"
RESULTS = HERE / "results"
ANCHORS = {1: (3.590355, 125.566576), 2: (7.1537, 125.6629), 24: (1.045, 121.95483)}


def read_grid(path):
    with netcdf_file(path, "r", mmap=False) as nc:
        v = nc.variables
        nx, ny = v["dimension"][:]
        x = np.linspace(*v["x_range"][:], nx)
        y = np.linspace(*v["y_range"][:], ny)
        z = v["z"][:].reshape(ny, nx)[::-1].astype(float)
        np.testing.assert_allclose(v["spacing"][:], (x[1]-x[0], y[1]-y[0]), atol=1.e-11, rtol=0)
        assert int(v["z"].node_offset) == 0 and np.isfinite(z).all()
        np.testing.assert_allclose(v["z_range"][:], [z.min(), z.max()], atol=1.e-6)
    return x, y, z


def check_mesh():
    grids = {}
    for n in range(1, 7):
        x, y, z = read_grid(HERE / "grids" / f"bathy.SD{n:02d}.grd")
        grids[n] = x, y, z
        spacing = (45, 15, 5, 5, 5, 5)[n-1]
        for axis in (x, y):
            np.testing.assert_allclose(np.diff(axis)*3600, spacing, atol=1.e-9, rtol=0)
        if n > 1:
            parent = grids[1 if n == 2 else 2]
            for a, b in zip((x, y), parent[:2]):
                assert np.all([np.min(abs(b-v)) < 1.e-10 for v in a[::3]])
                assert (len(a)-1) % 3 == 0
        print(f"SD{n:02d}  {len(x)} × {len(y)} nodes, {spacing}″, "
              f"{x[0]:g}–{x[-1]:g}° E, {y[0]:g}–{y[-1]:g}° N")
    return grids


def check_averaging(grids):
    # Only coarse nodes with all nine fine neighbours enter this comparison.
    unit = read_grid(HERE.parent / "unit-sources" / "data" / "bathy.SD02.grd")
    for n, fine in [(1, unit)] + [(2, grids[k]) for k in range(3, 7)]:
        x, y, h = fine
        xx, yy, coarse = grids[n]
        i = np.searchsorted(xx, x[3:-3:3]-1.e-8)
        j = np.searchsorted(yy, y[3:-3:3]-1.e-8)
        np.testing.assert_allclose(x[3:-3:3], xx[i], atol=1.e-10, rtol=0)
        np.testing.assert_allclose(y[3:-3:3], yy[j], atol=1.e-10, rtol=0)
        means = np.lib.stride_tricks.sliding_window_view(h, (3, 3))[2:-2:3, 2:-2:3].mean(axis=(-1, -2))
        diff = abs(means - coarse[j[:, None], i])
        if n == 1:
            np.testing.assert_allclose(means.astype("f4"), coarse[j[:, None], i], rtol=0, atol=1.e-10)
        print(f"SD0{n} versus 3 × 3 means on {len(x)} × {len(y)}, {diff.size} interior nodes, "
              f"median difference {np.median(diff):.6g} m, maximum {diff.max():.6g} m")


def check_strait(grid):
    """Compare 45″ depths with both editions of GEBCO near Pakiputan Strait."""
    x, y, depth = grid
    with (HERE.parent / "strait" / "data" / "nodes.csv").open() as f:
        rows = list(csv.DictReader(f))
    # Each 15″ node is the mean of four adjacent pixel elevations, with sign reversed.
    nodes = {(int(np.rint(float(r["lon"])*240)), int(np.rint(float(r["lat"])*240))):
             np.array([float(r["tile_mean4_m"]), float(r["gebco2026_mean4_m"])]) for r in rows}
    common = []
    for i, j in nodes:
        if i % 3 or j % 3:
            continue
        tile = [(i+a, j+b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
        if all(pt in nodes for pt in tile):
            d25, d26 = np.mean([nodes[pt] for pt in tile], axis=0)
            h = depth[np.argmin(abs(y-j/240)), np.argmin(abs(x-i/240))]
            common.append([i/240, j/240, h, d25, d26])
    values = np.array(common)
    assert len(values) == 14
    np.testing.assert_array_equal(values[:, 2], values[:, 4].astype("f4"))
    print(f"All {len(common)} SD01 nodes over the strait agree with GEBCO 2026 at grid precision")
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "strait_depths.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lon_deg", "lat_deg", "SD01_m", "GEBCO_2025_m", "GEBCO_2026_m"])
        w.writerows(sorted(common))


def layouts(path):
    entries = {}
    lines = path.read_text().splitlines()
    for line in lines[1:]:
        lat, lon, gid = line.split()[:3]
        entries[int(gid)] = (float(lat), float(lon))
    assert len(entries) == int(lines[0]) == len(lines)-1
    return entries


def check_cases(grids):
    count = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name in CASES:
            out = Path(tmp) / name
            build(name, out)
            layouts(out / "gauges.txt")
            rows = (out / "gridfile.dat").read_text().splitlines()
            assert len(rows) == (2 if name.endswith("_2grids") else 6)
            for n, row in enumerate(rows, 1):
                domain, parent, linear, bath, listing = row.split()
                assert domain == f"SD{n:02d}" and parent == ("SD01" if n <= 2 else "SD02")
                assert linear == "0" and (out / bath).is_file()
                disp = out / (out / listing).read_text().strip()
                if name.endswith("_2grids"):
                    assert disp.read_bytes() == (displacement("USGS_v2") / disp.name).read_bytes()
                    continue
                files = [disp]
                if name in FINAL:
                    files.append(displacement(name, vertical=True) / disp.name)
                for path in files:
                    for axis, expected in zip(read_grid(path)[:2], grids[n][:2]):
                        np.testing.assert_array_equal(axis, expected)
                    count += 1
    print(f"{count} displacement grids registered with their depth grids")


def node(grid, point):
    x, y, _ = grid
    lat, lon = point
    # JAGURS rounds in colatitude. A tie in latitude goes south.
    i = int(np.floor((lon-x[0])/(x[1]-x[0]) + .5))
    j = len(y)-1-int(np.floor((y[-1]-lat)/(y[1]-y[0]) + .5))
    return j, i


def distance(p, q):
    a, b, c, d = map(np.deg2rad, (*p, *q))
    v = np.sin((a-c)/2)**2 + np.cos(a)*np.cos(c)*np.sin((b-d)/2)**2
    return 12742*np.arcsin(np.sqrt(np.clip(v, 0, 1)))


def closest(grid, point, minimum):
    x, y, z = grid
    j, i = np.where((z > 0) & (z >= minimum))
    k = np.argmin(distance(point, (y[j], x[i])))
    return y[j[k]], x[i[k]]


def pond(grid, point):
    """Find the first uniform sea level connecting this node to the boundary."""
    j, i = node(grid, point)
    h = grid[2]
    components, _ = label(h > 0)
    cells = np.sum(components == components[j, i])
    levels = np.unique(np.r_[0., -h[h <= 0]])
    low, high = 0, len(levels)-1
    while low < high:
        k = (low+high)//2
        tags, _ = label(h >= -levels[k])
        if tags[j, i] in np.r_[tags[0], tags[-1], tags[:, 0], tags[:, -1]]:
            high = k
        else:
            low = k+1
    return cells, levels[low]


def check_gauges(grids):
    original = layouts(GAUGES / "gauges_original.txt")
    corrected = layouts(GAUGES / "gauges_corrected.txt")
    together = layouts(GAUGES / "gauges_original_and_corrected.txt")
    assert len(original) == 19 and len(corrected) == 22
    assert together == original | {i+2000: loc for i, loc in corrected.items()}
    with (GAUGES / "gauge_corrections.csv").open() as f:
        data = {int(r["gauge"]): r for r in csv.DictReader(f)}
    assert set(data) == set(corrected)
    for gid, target in corrected.items():
        r = data[gid]
        old = original[gid % 100]
        anchor = ANCHORS.get(gid % 100, old)
        n = max(k for k, (x, y, _) in grids.items()
                if y[0] <= anchor[0] <= y[-1] and x[0] <= anchor[1] <= x[-1])
        assert f"SD{n:02d}" == r["grid"]
        grid = grids[n]
        x, y, h = grid
        expected = anchor
        if gid in (1, 22, 25, 26, 27, 101, 102, 124):
            expected = closest(grid, anchor, 0 if gid == 1 else 5)
        np.testing.assert_allclose(target, expected, rtol=0, atol=5.1e-10)
        for point, prefix in ((old, "supplied"), (target, "corrected")):
            assert point == tuple(float(r[prefix+"_"+a+"_deg"]) for a in ("lat", "lon"))
            assert abs(h[node(grid, point)] - float(r[prefix+"_model_depth_m"])) < .000051
        assert abs(distance(old, target) - float(r["shift_from_supplied_km"])) < .0000051
        if r["node_to_instrument_km"]:
            j, i = node(grid, target)
            assert abs(distance(anchor, (y[j], x[i])) - float(r["node_to_instrument_km"])) < .0000051
    count, sill = pond(grids[3], corrected[1])
    assert count == 26 and pond(grids[3], corrected[101])[1] == 0
    print(f"Talengen pond, {count} cells, threshold {sill:.6f} m")
    x, y, h = grids[3]
    components, _ = label(h > 0)
    edge = np.unique(np.r_[components[0], components[-1], components[:, 0], components[:, -1]])
    j, i = np.where(np.isin(components, edge) & (h > 0))
    distances = distance(ANCHORS[1], (y[j], x[i]))
    k = distances.argmin()
    print(f"Nearest point connected to open water, {h[j[k], i[k]]:.4f} m, {distances[k]:.5f} km")
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "pond_after_displacement.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "pond_cells", "sill_m"])
        for name in CASES:
            if name.endswith("_2grids"):
                continue
            up = read_grid(displacement(name) / "disp.SD03.000.grd")[2]
            water, level = pond((x, y, h-up), corrected[1])
            assert water > 0 and level > 0
            w.writerow([name, water, level])
    with (RESULTS / "talengen.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pond_cells", "sill_m", "open_lat_deg", "open_lon_deg", "open_depth_m", "distance_km"])
        w.writerow([count, sill, y[j[k]], x[i[k]], h[j[k], i[k]], distances[k]])


if __name__ == "__main__":
    meshes = check_mesh()
    check_averaging(meshes)
    check_strait(meshes[1])
    check_gauges(meshes)
    check_cases(meshes)
