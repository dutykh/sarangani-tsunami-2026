# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Pakiputan Strait in two GEBCO grids and the bridge survey."""
import math
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "style"))
import house_style as hs

from matplotlib.colors import ListedColormap, Normalize
from matplotlib.patches import Rectangle


def rows(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def main(cells_csv, nodes_csv, survey_csv, out_pdf):
    hs.configure(family="latin-modern")
    cells = rows(cells_csv)
    lats = np.array(sorted({float(r["latitude"]) for r in cells}))
    lons = np.array(sorted({float(r["longitude"]) for r in cells}))
    grids = {}
    for key in ("GEBCO_2025_m", "GEBCO_2026_m"):
        g = np.full((len(lats), len(lons)), np.nan)
        for r in cells:
            a = int(np.argmin(np.abs(lats - float(r["latitude"]))))
            b = int(np.argmin(np.abs(lons - float(r["longitude"]))))
            g[a, b] = float(r[key])
        grids[key] = g
    d = 1.0 / 240.0
    xe = np.r_[lons - d / 2, lons[-1] + d / 2]
    ye = np.r_[lats - d / 2, lats[-1] + d / 2]
    nodes = rows(nodes_csv)
    dry = [(float(r["lon"]), float(r["lat"])) for r in nodes
           if float(r["unit_depth_m"]) <= 0 and 125.650 <= float(r["lon"]) <= 125.672 and 7.105 <= float(r["lat"]) <= 7.120]
    survey = [(float(r["lon"]), float(r["lat"]), float(r["depth_m"])) for r in rows(survey_csv)
              if ye[0] <= float(r["lat"]) <= ye[-1]]

    depth_map = plt.get_cmap("cavity")
    norm = Normalize(0.0, 45.0)
    land = ListedColormap([hs.MIST])
    fig, axes = plt.subplots(1, 2, figsize=(hs.WIDTH, 2.9), sharey=True, layout="constrained")
    titles = {"GEBCO_2025_m": "(a) GEBCO 2025", "GEBCO_2026_m": "(b) GEBCO 2026"}
    image = None
    for ax, key in zip(axes, ("GEBCO_2025_m", "GEBCO_2026_m")):
        elev = grids[key]
        water = np.ma.masked_where(elev >= 0, -elev)
        ground = np.ma.masked_where(elev < 0, np.zeros_like(elev))
        ax.pcolormesh(xe, ye, ground, cmap=land, shading="flat", rasterized=True)
        image = ax.pcolormesh(xe, ye, water, cmap=depth_map, norm=norm, shading="flat", rasterized=True)
        ax.scatter([p[0] for p in survey], [p[1] for p in survey], c=[p[2] for p in survey], cmap=depth_map,
                   norm=norm, s=15, marker="o", edgecolors=hs.WINE, linewidths=0.8, zorder=4)
        if key == "GEBCO_2026_m":
            x0 = min(p[0] for p in dry) - d / 2
            x1 = max(p[0] for p in dry) + d / 2
            y0 = min(p[1] for p in dry) - d / 2
            y1 = max(p[1] for p in dry) + d / 2
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=hs.INK,
                                   linestyle=(0, (3.0, 1.5)), linewidth=0.8, zorder=5))
        ax.set_xlim(125.6375, 125.6917)
        ax.set_ylim(ye[0], ye[-1])
        ax.set_aspect(1.0 / math.cos(math.radians(7.11)))
        ax.set_xticks([125.64, 125.66, 125.68], ["125.64", "125.66", "125.68"])
        ax.set_xlabel(r"longitude ($^\circ$E)")
        hs.panel(ax, titles[key])
    axes[0].set_ylabel(r"latitude ($^\circ$N)")
    hs.colorbar(fig, image, list(axes), label="water depth (m)")
    out_pdf.parent.mkdir(exist_ok=True)
    hs.save(fig, out_pdf)
    plt.close(fig)
    print("written", out_pdf)


if __name__ == "__main__":
    data = HERE / "data"
    main(data / "pakiputan_strait.csv", data / "nodes.csv", data / "survey.csv",
         ROOT / "figures/fig_strait.pdf")
