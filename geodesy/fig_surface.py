# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Six-gauge initial surfaces and checkerboard resolution."""

import numpy as np
from plotting import plt, hs, save, panel_map, color
from records import get
from sea_grid import cropbox, bump_field


def surface_plot():
    fig = plt.figure(figsize=(hs.WIDTH, 6.65), layout="none")
    v = get("surface_amplitudes")
    x, y, h = cropbox()
    extent = (124.3, 126.0, 4.2, 6.5)
    col = hs.SIGNED_COLORMAP
    for j, (name, title) in enumerate(
        [
            ("all", "(a) Estimate"),
            ("no_ridge_up", "(b) No ridge uplift"),
            ("no_south_up", "(c) No uplift south"),
        ]
    ):
        ax = panel_map(fig, j, 0.637, 0.327, title, extent)
        ax.set_xlabel("")
        z = bump_field(x, y, v[name].values)
        assert np.abs(z[h > 0]).max() <= 0.6
        ax.pcolormesh(
            x,
            y,
            np.ma.masked_where(h <= 0, z),
            cmap=col,
            shading="nearest",
            vmin=-0.6,
            vmax=0.6,
            rasterized=True,
        )
    color(fig, 0.20, 0.578, 0.66, col, -0.6, 0.6, "Initial sea level (m)")
    fields = get("surface_checkerboard").query("scale==4")
    for j, (name, title) in enumerate(
        [("input_m", "(d) Input, 48 km"), ("median_m", "(e) Median recovery")]
    ):
        ax = panel_map(fig, j, 0.139, 0.327, title, extent)
        ax.scatter(
            fields.lon,
            fields.lat,
            c=fields[name],
            s=25,
            cmap=col,
            vmin=-0.20,
            vmax=0.20,
            lw=0,
            marker="s",
        )
    color(fig, 0.134, 0.044, 0.495, col, -0.20, 0.20, "Gaussian amplitude (m)")
    scores = get("surface_checkerboard_scores")
    ax = fig.add_axes([0.749, 0.14, 0.222, 0.32])
    ax.set_title("(f) Resolution", loc="left", fontsize=9, pad=5.0)
    for zone, label, m, ls, clr in [
        ("north", "North", "o", "-", hs.NAVY),
        ("south", "South", "s", "--", hs.WINE),
    ]:
        u = scores[scores.subset == zone]
        ax.plot(
            u.scale * 12,
            u.corr_trial,
            ls=ls,
            color=clr,
            marker=m,
            ms=4,
            mfc="white",
            mew=1.0,
            lw=1.1,
            label=label,
        )
    ax.set(xlim=(9, 51), ylim=(-0.03, 1.015), xticks=[12, 24, 48], yticks=[0, 0.25, 0.5, 0.75, 1])
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.tick_params(labelsize=8, pad=2)
    ax.set_xlabel("Block size (km)", fontsize=8.7, labelpad=2)
    ax.set_ylabel("Correlation", fontsize=8.7, labelpad=1.5)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.52, -0.25),
        frameon=False,
        fontsize=8.2,
        handlelength=1.8,
        ncol=1,
    )
    save(fig, "fig_surface")


if __name__ == "__main__":
    surface_plot()
