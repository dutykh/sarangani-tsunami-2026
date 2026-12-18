# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Measured and predicted line-of-sight displacement on the coherent radar footprint."""

import numpy as np
from matplotlib.colors import AsinhNorm
from plotting import plt, hs, geo, save
from records import DATA


def radar():
    fig, axes = plt.subplots(2, 3, figsize=(hs.WIDTH, 6.75), layout="constrained")
    norm = AsinhNorm(linear_width=0.04, vmin=-1.2, vmax=1.2)
    for row, b in enumerate(("sb6", "sb7")):
        a = np.load(DATA / (b + "_observed.npz"))
        lon, lat = a["lon"], a["lat"]
        obs = a["toward_mm"].astype(float) / 1000.0
        pred = np.load(DATA / (b + "_predicted.npz"))["predicted_m"]
        res = obs - pred
        # The drawing uses the exact retained footprint and one common colour law.
        bx = (lon[1] - lon[0]) / 2
        by = (lat[0] - lat[1]) / 2
        for col, (v, label) in enumerate(
            zip([obs, pred, res], ["Observed", "Predicted", "Residual"])
        ):
            ax = axes[row, col]
            grid = v
            img = ax.imshow(
                grid,
                norm=norm,
                cmap=hs.SIGNED_COLORMAP,
                interpolation="nearest",
                rasterized=True,
                extent=(lon[0] - bx, lon[-1] + bx, lat[-1] - by, lat[0] + by),
            )
            geo(
                ax,
                lon[0] - 0.02,
                lon[-1] + 0.02,
                5.50 if row == 0 else 5.75,
                7.28 if row == 0 else 7.38,
            )
            ax.set_xticks([125.3, 125.6, 125.9] if row == 0 else [124.7, 125.0, 125.3])
            ax.set_yticks([5.6, 6.0, 6.4, 6.8, 7.2] if row == 0 else [6.0, 6.4, 6.8, 7.2])
            ax.set_title("(" + chr(97 + 3 * row + col) + ") " + label, loc="left")
            if col == 0:
                ax.set_ylabel(("Scene " + b[-1]) + " latitude ($^\\circ$N)")
            else:
                ax.tick_params(labelleft=False)
            if row == 1:
                ax.set_xlabel("Longitude ($^\\circ$E)")
    ticks = [-1.2, -0.4, -0.1, -0.03, 0, 0.03, 0.1, 0.4, 1.2]
    cb = fig.colorbar(
        img,
        ax=axes,
        location="bottom",
        fraction=0.055,
        pad=0.03,
        aspect=32,
        ticks=ticks,
        extend="both",
    )
    cb.set_ticklabels(["$" + f"{v:g}" + "$" for v in ticks])
    cb.set_label("Approach to satellite (m), asinh scale")

    save(fig, "fig_radar")


if __name__ == "__main__":
    radar()
