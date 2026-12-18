# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Locate the narrow uplift maximum of KK all data on the two outer grids."""
import numpy as np
from scipy.ndimage import label

from displacement import BATHY, RUNS, TT, Grid, evaluate, patches, source, write_rows, xy


def peak(system, mesh, radius):
    grid = Grid.read(RUNS / "KK_S4" / "disp.multrupt" / f"disp.{mesh}.000.grd")
    depth = Grid.read(BATHY / f"bathy.{mesh}.grd")
    # Evaluate the dislocations directly within about 23 km of the tabulated peak.
    j, i = np.unravel_index(grid.z.argmax(), grid.z.shape)
    row, col = (slice(k-radius, k+radius+1) for k in (j, i))
    x, y = np.meshgrid(grid.x[col], grid.y[row])
    z = evaluate(x.ravel(), y.ravel(), system, "pyrocko")[:, 2].reshape(x.shape)
    delta = z - grid.z[row, col]
    where = np.unravel_index(z.argmax(), x.shape)
    biggest = np.unravel_index(np.abs(delta).argmax(), x.shape)
    u, v = xy(x, y)
    distance = np.hypot(u[biggest]-u[where], v[biggest]-v[where])
    regions, _ = label(z >= .75*z.max())
    cap = regions == regions[where]
    if cap[[0, -1]].any() or cap[:, [0, -1]].any():
        raise ValueError("The uplift maximum reaches the edge of the evaluation window")
    return dict(grid=mesh, lon_deg=x[where], lat_deg=y[where], depth_m=depth.z[row, col][where],
                peak_m=z.max(), tabulated_peak_m=grid.z.max(), largest_error_m=abs(delta[biggest]),
                error_distance_km=distance/1000, nodes_75pct=cap.sum(),
                span_EW_km=np.ptp(u[cap])/1000, span_NS_km=np.ptp(v[cap])/1000)


if __name__ == "__main__":
    system = patches(source("KK_S4"))
    rows = [peak(system, "SD01", 17), peak(system, "SD02", 50)]
    TT.mkdir(exist_ok=True, parents=True)
    write_rows(TT / "KK_S4_peak.csv", rows)
    for r in rows:
        print(f"{r['grid']} peak {r['peak_m']:.5f} m in {r['depth_m']:.2f} m of water, "
              f"span at 75% of peak {r['span_NS_km']:.2f} × {r['span_EW_km']:.2f} km")
