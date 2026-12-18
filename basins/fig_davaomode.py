# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""The three gravest Davao Gulf modes, with a common saturated amplitude scale."""

from pathlib import Path
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "style"))
import house_style as hs

RES = Path(__file__).resolve().parent / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def make_davaomode():
    hs.configure(family="latin-modern")
    data = np.load(RES / "davao_shapes.npz")
    lon, lat, wet, phi, period = data["lon"], data["lat"], data["wet"], data["phi"], data["period_min"]
    gauge = (125.6629, 7.1537)
    fig, axes = plt.subplots(1, 3, figsize=(hs.WIDTH, 3.2), layout="constrained")
    for k, ax in enumerate(axes):
        field = np.where(wet, phi[k] / np.nanmax(np.abs(np.where(wet, phi[k], np.nan))), np.nan)
        image = ax.pcolormesh(
            lon,
            lat,
            field,
            shading="nearest",
            vmin=-0.4,
            vmax=0.4,
            cmap=hs.SIGNED_COLORMAP,
            rasterized=True,
        )
        ax.contour(lon, lat, wet.astype(float), [0.5], colors=hs.SLATE, linewidths=0.4)
        ax.scatter(
            [gauge[0]], [gauge[1]], s=13, facecolors="white", edgecolors=hs.INK, linewidth=0.7, zorder=5
        )
        hs.panel(ax, f"({chr(97 + k)}) Mode {k + 1}, {period[k]:.1f} min")
        ax.set_aspect(1.01)
        ax.set_xlabel(r"Longitude ($^\circ$E)")
    axes[0].set_ylabel(r"Latitude ($^\circ$N)")
    fig.colorbar(
        image,
        ax=axes.tolist(),
        location="bottom",
        shrink=0.85,
        extend="both",
        label="Surface elevation relative to the largest value of each mode",
    )
    out = FIG / "fig_davaomode.pdf"
    hs.save(fig, out)
    plt.close(fig)
    print("written", out)


if __name__ == "__main__":
    make_davaomode()
