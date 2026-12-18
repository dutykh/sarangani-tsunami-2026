# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Group speeds and guided arrival times from three sections along the ridge."""

import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib
from matplotlib import font_manager

# The installed Latin Modern family includes several optical sizes under one family name.
# Select the original design size independently of font discovery order.
font_manager.fontManager.ttflist.sort(key=lambda f: Path(f.fname).name != "lmroman12-regular.otf")
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "style"))
import house_style as hs

RES = Path(__file__).resolve().parent / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def figure():
    hs.configure(usetex=False)
    delays = rows(RES / "ridge_airy_path_delays.csv")
    curves = rows(RES / "ridge_airy_local_curves.csv")
    fig, axes = plt.subplots(
        2, 3, figsize=(hs.WIDTH, 4.65), layout="constrained", sharex=True, sharey="row"
    )
    from matplotlib.lines import Line2D

    for k, lat in enumerate([5.4, 5.2, 4.8]):
        axes[0, k].set_title(f"Source at {lat:.1f}° N", loc="left")
        axes[1, k].set_xlabel("Period (min)")
        for name, c, style in [("GEBCO", hs.NAVY, "-"), ("SD02", hs.WINE, hs.DASHES[1])]:
            z = [
                r
                for r in curves
                if r["bathymetry"] == name
                and float(r["section_lat"]) == lat
                and r["mode"] == "1"
                and r["side"] in ("both", "east")
            ]
            t = [float(r["period_min"]) for r in z]
            v = [float(r["group_m_s"]) if r["trapped"] == "True" else np.nan for r in z]
            axes[0, k].plot(t, v, color=c, ls=style, lw=1.0)
            opts = [(0.05, 0.5), (0.025, 0.5), (0.025, 0.25), (0.0125, 0.5)]
            series = []
            for dl, step in opts:
                q = [
                    r
                    for r in delays
                    if r["bathymetry"] == name
                    and float(r["source_lat"]) == lat
                    and r["mode"] == "1"
                    and float(r["dlat"]) == dl
                    and float(r["mesh_km"]) == step
                ]
                tm = np.array([float(r["period_min"]) for r in q])
                series.append(np.array([float(r["arrival_min"]) for r in q]))
            a = np.array(series)
            valid = np.any(np.isfinite(a), axis=0)
            lower = np.where(np.isfinite(a), a, np.inf).min(axis=0)
            upper = np.where(np.isfinite(a), a, -np.inf).max(axis=0)
            axes[1, k].fill_between(tm, lower, upper, where=valid, color=c, alpha=0.12, lw=0)
            axes[1, k].plot(tm, a[2], color=c, ls=style, lw=1.0)
        for ax in axes[:, k]:
            ax.axvspan(11.4, 14, color=hs.SAND, alpha=0.65, zorder=-3)
            ax.set_xlim(5, 21)
        axes[1, k].axhline(94.3, color=hs.SLATE, ls=hs.DASHES[2], lw=0.82)
    axes[0, 0].set_ylabel("Local group speed (m/s)")
    axes[1, 0].set_ylabel("Arrival at Talengen (min)")
    axes[1, 0].set_ylim(48, 180)
    handles = [
        Line2D([], [], color=hs.NAVY, label="GEBCO"),
        Line2D([], [], color=hs.WINE, ls=hs.DASHES[1], label="SD02"),
        Line2D([], [], color=hs.SLATE, ls=hs.DASHES[2], label="94.3 min trough"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=3)
    hs.save(fig, FIG / "fig_ridge.pdf")


if __name__ == "__main__":
    figure()
