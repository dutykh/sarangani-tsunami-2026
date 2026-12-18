# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Two elastic structures and the whitened radar response to a metre of slip."""

from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.colors import Normalize, LogNorm
from matplotlib.ticker import FuncFormatter
from matplotlib.cm import ScalarMappable
from plotting import plt, hs, coast, poly, geo, save
from records import get


def landslip():
    d = get("resolution").query("model=='pair'")
    l = get("resolution").query("model=='layered'")
    fig = plt.figure(figsize=(hs.WIDTH, 5.13), layout="none")
    axes = [
        fig.add_axes([0.104 + 0.304 * j, 0.565 - 0.463 * i, 0.262, 0.372])
        for i in range(2)
        for j in range(3)
        if i == 1 or j != 2
    ]
    modes = [
        ("deep", d, "(a) Half-space"),
        ("deep", l, "(b) Layered"),
        ("shallow", d, "(c) Half-space"),
        ("shallow", l, "(d) Layered"),
        ("shallow", d, "(e) Sensitivity"),
    ]
    cmaps = (hs.DENSITY_COLORMAP, hs.SECOND_COLORMAP)
    norms = (Normalize(0, 6), LogNorm(0.005, 20))
    for i, (ax, (sheet, q, title)) in enumerate(zip(axes, modes)):
        u = q[q.sheet == sheet]
        vals = u.LOS_snr if i == 4 else u.slip_m
        k = int(i == 4)
        assert vals.max() <= norms[k].vmax and vals.min() >= norms[k].vmin, (
            i,
            vals.min(),
            vals.max(),
        )
        im = PolyCollection(
            poly(u),
            array=vals.values,
            norm=norms[k],
            cmap=cmaps[k],
            edgecolors=hs.MIST,
            linewidths=0.32,
        )
        ax.add_collection(im)
        ax.add_collection(LineCollection(coast(), colors=hs.INK, linewidths=0.5))
        geo(ax, 124.5, 126.1, 4.34, 6.26)
        ax.set_xticks([124.7, 125.3, 125.9])
        ax.set_yticks([4.5, 5.0, 5.56, 6.0])
        ax.set_yticklabels(["4.5", "5", "5.56", "6"])
        ax.set_title(title, fontsize=9, loc="left")
        ax.tick_params(axis="both", labelsize=8)
        if i in (0, 2):
            ax.set_ylabel(sheet.capitalize() + " ($^\\circ$N)", fontsize=9)
        else:
            ax.tick_params(labelleft=False)
        if i >= 2:
            ax.set_xlabel("Longitude ($^\\circ$E)", fontsize=9)
        else:
            ax.tick_params(labelbottom=False)
    for k, (y, text, ticks) in enumerate(
        [
            (0.855, "Slip (m)", [0, 1, 2, 3, 4, 5, 6]),
            (0.669, "Radar noise units per m", [0.005, 0.05, 0.5, 5, 20]),
        ]
    ):
        ca = fig.add_axes([0.719, y, 0.25, 0.022])
        cb = fig.colorbar(
            ScalarMappable(norm=norms[k], cmap=cmaps[k]),
            cax=ca,
            orientation="horizontal",
            ticks=ticks,
            format=FuncFormatter(lambda v, pos: f"{v:g}"),
        )
        cb.minorticks_off()
        cb.ax.tick_params(labelsize=7.4, pad=2)
        ca.set_title(text, fontsize=8.6, pad=5)

    save(fig, "fig_landslip")


if __name__ == "__main__":
    landslip()
