# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Wave-by-wave comparison with the four earlier west-dipping sources."""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "style"))
import house_style as hs

DATA = ROOT / "sources" / "results"
FIG_OUT = ROOT / "figures"
FIG_OUT.mkdir(exist_ok=True)


def main():
    hs.configure(family="latin-modern")
    models = {
        "USGS_v1": ("USGS v1", hs.WINE, (0, (5.0, 2.0))),
        "KK_USGSGRID": ("KK on USGS plane", hs.TEAL, (0, (1.6, 1.6))),
        "KK_BEST": ("KK best plane", hs.OCHRE, (0, (5.0, 1.5, 1.5, 1.5))),
        "KK_S4": ("KK all data", hs.PLUM, (0, (1.0, 1.2))),
    }
    waves = np.load(DATA / "early_curves.npz")
    panels = [
        ("DART", 80, 130, "(a) DART 52405", "Model delay 0.95 min"),
        ("Talengen", 0, 150, "(b) Talengen", "Gauge point in 16.39 m of water"),
        ("Davao", 0, 240, "(c) Davao", "Gauge point in 50.65 m of water"),
        ("Bitung", 30, 150, "(d) Bitung", ""),
    ]
    fig, axs = plt.subplots(4, 1, figsize=(hs.WIDTH, 7.2), layout="constrained")
    legend = []
    point = None
    for ax, (station, lo, hi, title, sub) in zip(axs, panels):
        scale = 100.0 if station == "DART" else 1.0
        for model in ("observed", *models):
            z = waves[f"{model}_{station}"]
            t = np.round(np.arange(len(z)) + .3, 2)
            sel = (t >= lo) & (t <= hi)
            if model == "observed":
                st = dict(color=hs.INK, ls="-", lw=1.1, zorder=4, label="Observed")
            else:
                lbl, col, dash = models[model]
                st = dict(color=col, ls=dash, lw=1.05, zorder=2, label=lbl)
            line, = ax.plot(t[sel], z[sel] * scale, **st)
            if station == "DART":
                legend.append(line)
            if model == "observed" and station == "Talengen":
                picks = [34.3, 94.3, 100.3]
                point, = ax.plot(picks, np.interp(picks, t, z), ls="none", marker="o",
                                 mfc="white", mec=hs.INK, mew=1.0, ms=4.8, zorder=5,
                                 label="Talengen at 34.3, 94.3, 100.3 min")
        hs.panel(ax, title)
        if sub:
            ax.set_title(sub, loc="right", fontsize=7.2, color=hs.SLATE)
        ax.set_xlim(lo, hi)
        ax.set_xticks(np.arange(lo, hi + 1, 10 if station == "DART" else 30))
        ax.set_ylabel("Level (cm)" if station == "DART" else "Level (m)")
    axs[-1].set_xlabel("Minutes after the earthquake origin")
    fig.legend(handles=[*legend, point], loc="outside upper center", ncol=3, frameon=False)
    out = FIG_OUT / "fig_threesources.pdf"
    hs.save(fig, out)
    plt.close(fig)
    print("written", out)


if __name__ == "__main__":
    main()
