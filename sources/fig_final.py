# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Nonlinear six-grid simulations of the joint sources and two reference models."""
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
    waves = np.load(DATA / "matched.npz")
    t = np.round(np.arange(240) + .3, 2)
    specs = [
        ("KK on the USGS plane", "KK_USGSGRID", "240"),
        ("USGS v2", "USGS_v2", "240"),
        ("two faults, land and sea", "double", "plot"),
        ("continued plane, all data", "long", "plot"),
    ]
    styles = {
        "KK on the USGS plane": {"color": hs.TEAL, "linestyle": (0, (1.6, 1.6))},
        "two faults, land and sea": {"color": hs.NAVY, "linestyle": (0, (5.0, 2.0))},
        "continued plane, all data": {"color": hs.LILAC, "linestyle": (0, (5.0, 1.5, 1.5, 1.5))},
        "USGS v2": {"color": hs.WINE, "linestyle": (0, (7.0, 1.5, 1.2, 1.5, 1.2, 1.5))},
    }
    panels = [
        ("DART", 5, (80, 115), 100.0, "(a) DART 52405"),
        ("Talengen", 1, (20, 120), 1.0, "(b) Talengen, in 16.39 m of water"),
        ("Davao", 2, (20, 200), 1.0, "(c) Davao, in 50.65 m of water"),
        ("Bitung", 3, (40, 130), 1.0, "(d) Bitung"),
    ]
    hs.configure(family="latin-modern")
    fig, axes = plt.subplots(2, 2, figsize=(hs.WIDTH, 4.6), layout="constrained")
    handles = {}
    for ax, (station, gauge, (t0, t1), scale, title) in zip(axes.ravel(), panels):
        obs = waves[f"observed_{station}_240"]
        h, = ax.plot(t, obs * scale, color=hs.INK, lw=1.1)
        handles["record"] = h
        for label, key, suffix in specs:
            curve = waves[f"{key}_{station}_{suffix}"]
            h, = ax.plot(t, curve * scale, lw=0.9, **styles[label])
            handles[label] = h
        ax.set_xlim(t0, t1)
        hs.panel(ax, title)
        ax.set_xlabel(r"$t$ (min)")
    for ax, unit in zip(axes.ravel(), ("cm", "m", "m", "m")):
        ax.set_ylabel(rf"$\eta$ ({unit})")
    names = ["record"] + [label for label, *_ in specs]
    hs.legend_outside(fig, where="upper", ncol=3, handles=[handles[n] for n in names], labels=names)
    out = FIG_OUT / "fig_final.pdf"
    hs.save(fig, out)
    plt.close(fig)
    print("written", out)


if __name__ == "__main__":
    main()
