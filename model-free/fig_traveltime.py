# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Time residuals of the point source for four choices of stations."""

import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib
from matplotlib import font_manager

# The installed Latin Modern family includes several optical sizes under one family name.
# Select the original design size independently of font discovery order.
font_manager.fontManager.ttflist.sort(key=lambda f: Path(f.fname).name != "lmroman17-regular.otf")
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "style"))
import house_style as hs

RES = Path(__file__).resolve().parent / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def figure():
    hs.configure(usetex=False)
    with (RES / "point_fit.csv").open() as stream:
        best = list(csv.DictReader(stream))
    for row in best:
        for k in ("lon", "lat", "mean_excess_min"):
            row[k] = np.float32(row[k]) if k == "mean_excess_min" else float(row[k])
    fields = np.load(RES / "timing.npz")
    x, y, h = fields["lon"], fields["lat"], fields["depth_m"]
    fig, ax = plt.subplots(2, 2, figsize=(hs.WIDTH, 5.8), layout="constrained")
    for axis, (label, title), b in zip(
        ax.flat,
        [
            ("all", "All 12 stations"),
            ("no_indonesia", "Indonesian stations omitted"),
            ("no_kiamba", "Kiamba omitted"),
            ("neither", "Both omissions"),
        ],
        best,
    ):
        a = fields[label]
        im = axis.pcolormesh(
            x,
            y,
            a,
            cmap=hs.DENSITY_COLORMAP + "_r",
            vmin=0,
            vmax=12,
            shading="nearest",
            rasterized=True,
        )
        axis.contour(x, y, h, [0], colors=hs.SLATE, linewidths=0.4)
        axis.contour(x, y, a, levels=[b["mean_excess_min"] + 1], colors=hs.WINE, linewidths=0.85)
        axis.scatter([b["lon"]], [b["lat"]], facecolors="white", edgecolors=hs.INK, marker="*", s=39)
        axis.set_title(title, loc="left")
        axis.set_aspect(1.01)
    for a in ax[:, 0]:
        a.set_ylabel("Latitude (°N)")
    for a in ax[-1]:
        a.set_xlabel("Longitude (°E)")
    fig.colorbar(
        im,
        ax=ax.ravel().tolist(),
        location="bottom",
        extend="max",
        shrink=0.88,
        label="Mean timing error outside the ±2 min window (min)",
    )
    hs.save(fig, FIG / "fig_traveltime.pdf")


if __name__ == "__main__":
    figure()
