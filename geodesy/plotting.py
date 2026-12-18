# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Common coastlines, axes and colour bars of the four maps."""

import sys
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter
from matplotlib.collections import LineCollection
from records import read
from sea_grid import ridge_axis

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "style"))
import house_style as hs

hs.configure(family="latin-modern")


def save(fig, name):
    dest = ROOT / "figures"
    dest.mkdir(exist_ok=True)
    hs.save(fig, dest / (name + ".pdf"))
    plt.close(fig)


ref_lon, ref_lat = 125.25, 5.6
e2 = 6.6943799901413165e-3
r = np.pi / 180 * 6378.137
w = np.sqrt(1 - e2 * np.sin(np.deg2rad(ref_lat)) ** 2)
dx, dy = r * np.cos(np.deg2rad(ref_lat)) / w, r * (1 - e2) / w**3


def coast():
    return [
        q[["lon", "lat"]].values
        for _, q in read("coastline").groupby("segment", sort=False)
        if len(q) > 1
    ]


def poly(p):
    s, d = np.deg2rad(p.strike.to_numpy()), np.deg2rad(p.dip.to_numpy())
    a = p.length_km.to_numpy() / 2
    b = p.width_km.to_numpy() / 2 * np.cos(d)
    u = np.stack([a * np.sin(s) / dx, a * np.cos(s) / dy], axis=1)
    v = np.stack([b * np.cos(s) / dx, -b * np.sin(s) / dy], axis=1)
    c = p[["lon", "lat"]].values
    return np.stack([c - u - v, c + u - v, c + u + v, c - u + v], axis=1)


def geo(ax, x0, x1, y0, y1):
    ax.set(xlim=(x0, x1), ylim=(y0, y1))
    ax.set_aspect(dy / dx)
    ax.ticklabel_format(axis="both", useOffset=False)


def panel_map(fig, j, y, H, title, extent, latitude=True):
    ax = fig.add_axes([0.100 + 0.303 * j, y, 0.264, H])
    geo(ax, *extent)
    ax.set_xticks([124.6, 125.2, 125.8])
    ax.set_yticks([4.5, 5, 5.5, 6])
    ax.set_yticklabels(["4.5", "5", "5.5", "6"])
    ax.set_title(title, loc="left", fontsize=9, pad=5.0)
    ax.tick_params(labelsize=8, pad=2)
    ax.add_collection(LineCollection(coast(), colors=hs.INK, linewidths=0.45, zorder=3))
    ax.axhline(5.0, color=hs.INK, lw=0.67, ls=(0, (3, 3)), zorder=4)
    lat, lon = ridge_axis()
    k = (lat >= 4.4) & (lat <= 5.0)
    for d in (-15.0, 15.0):
        ax.plot(lon[k] + d / dx, lat[k], ls=":", lw=0.82, color=hs.INK, zorder=4)
    if latitude and j == 0:
        ax.set_ylabel("Latitude ($^\\circ$N)", fontsize=9)
    else:
        ax.tick_params(labelleft=False)
    ax.set_xlabel("Longitude ($^\\circ$E)", fontsize=8.7, labelpad=2)
    return ax


def color(fig, x, y, w, cm, a, b, txt):
    cb = fig.colorbar(
        ScalarMappable(norm=Normalize(a, b), cmap=cm),
        cax=fig.add_axes([x, y, w, 0.015]),
        orientation="horizontal",
        ticks=np.linspace(a, b, 5),
        format=FuncFormatter(lambda v, pos: "$-$" + f"{abs(v):g}" if v < 0 else f"{v:g}"),
    )
    cb.ax.tick_params(labelsize=8, pad=1)
    cb.set_label(txt, fontsize=8.8, labelpad=3)
    cb.minorticks_off()
