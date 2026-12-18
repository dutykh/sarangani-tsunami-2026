# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Joint slip fields and the distribution of apparent southern slip from northern sources."""

from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from plotting import plt, hs, save, panel_map, color, poly
from records import get


def joint_plot():
    fig = plt.figure(figsize=(hs.WIDTH, 5.79), layout="none")
    d = get("double")
    l = get("long")
    items = [
        (d[d.sheet == "deep"], "(a) Pair, deep"),
        (d[d.sheet == "shallow"], "(b) Pair, shallow"),
        (l, "(c) Long plane"),
    ]
    for j, (p, title) in enumerate(items):
        ax = panel_map(fig, j, 0.591, 0.36, title, (124.37, 126.12, 4.24, 6.45))
        pts = poly(p)
        assert p.slip_m.max() <= 6.0
        ax.add_collection(
            PolyCollection(
                pts,
                array=p.slip_m.values,
                norm=Normalize(0, 6),
                cmap=hs.DENSITY_COLORMAP,
                edgecolors=hs.MIST,
                linewidths=0.21,
            )
        )
    color(fig, 0.20, 0.497, 0.66, hs.DENSITY_COLORMAP, 0, 6, "Slip (m)")
    ax = fig.add_axes([0.155, 0.137, 0.647, 0.207])
    ax.set_title("(d) Moment south of $5^\\circ$N", loc="left", fontsize=9, pad=5)
    side = fig.add_axes([0.828, 0.137, 0.148, 0.207], frameon=False)
    side.set_title("At least as large", loc="center", fontsize=8.5, pad=5)
    side.tick_params(length=0, pad=0)
    side.set(xticks=[], yticks=[], ylim=(-0.45, 2.45), xlim=(0, 1))
    for j, key in enumerate(["double", "bend", "long"]):
        measured = 100 * get(key + "_models").iloc[0].frac500
        u = get(key + "_leakage")
        a, b, z = 100 * u.frac500.quantile([0.025, 0.5, 0.975])
        assert max(z, measured) < 20.0 and len(u) == 100
        y = 2 - j
        ax.plot(
            [a, z],
            [y - 0.12, y - 0.12],
            lw=1.5,
            color=hs.TEAL,
            solid_capstyle="butt",
            marker="|",
            ms=5,
        )
        ax.plot(b, y - 0.12, marker="s", color=hs.TEAL, ms=4.2, mfc="white", mew=1.0, ls="none")
        ax.plot(measured, y + 0.13, color=hs.WINE, marker="D", ms=4.6, mew=0.5, ls="none")
        side.text(
            0.5,
            y,
            f"{int(sum(100 * u.frac500 >= measured))} of 100",
            fontsize=8.4,
            ha="center",
            va="center",
            color=hs.INK,
        )
    ax.set_xlim(0, 20)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_ylim(-0.45, 2.45)
    ax.set_yticks([0, 1, 2], labels=["Long plane", "Bend", "Pair"])
    ax.tick_params(axis="y", length=0, pad=6, labelsize=8.5)
    ax.tick_params(axis="x", labelsize=8)
    percent = r"\%" if plt.rcParams["text.usetex"] else "%"
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}" + percent))
    ax.spines["left"].set_visible(False)
    h = [
        Line2D([], [], ls="none", color=hs.WINE, marker="D", ms=4.4, label="Fit to observations"),
        Line2D(
            [],
            [],
            color=hs.TEAL,
            ls="-",
            marker="s",
            ms=4,
            mfc="white",
            mew=1.0,
            lw=1.4,
            label="Northern source, median and central 95" + percent,
        ),
    ]
    ax.legend(
        handles=h,
        loc="upper center",
        bbox_to_anchor=(0.55, -0.227),
        ncol=2,
        fontsize=8.3,
        frameon=False,
        columnspacing=1.8,
        handlelength=2.1,
    )
    save(fig, "fig_joint")


if __name__ == "__main__":
    joint_plot()
