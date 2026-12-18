# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Moment assigned south of 5° N in null and reverse experiments."""

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from files import DATA, records
from table_models import comparison

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "style"))
import house_style as hs

FIG_OUT = ROOT / "figures"


def main():
    hs.configure(family="latin-modern", base=8.0)
    fits = {r["case"]: float(r["south_percent"]) for r in records(DATA / "seismic_fits.csv")}

    def load(name, col="south_percent"):
        rows = records(DATA / "null_tests" / (name + ".csv"))
        out = {}
        for test in ("null", "reverse"):
            sample = [r for r in rows if r["test"] == test]
            out[test] = np.array([float(r[col]) for r in sample if int(r["draw"]) > 0])
            out[test + "_noiseless"], = [float(r[col]) for r in sample if int(r["draw"]) == 0]
        return out

    # The four baseline marks use the slip models at millimetre precision.
    shares = {name: float(f"{share:.3f}") for name, _, _, share, _, _ in comparison()}
    panels = [
        ("(a) R1, regional waveforms", load("regional", "R1_south_percent"), shares["R1"], None),
        ("(b) R2, regional waveforms", load("regional", "R2_south_percent"), shares["R2"], None),
    ]
    for dataset, label, first, baseline in (
        ("teleseismic", "Teleseismic alone", "c", None),
        ("teleseismic_geodetic", "Teleseismic and geodetic", "e", shares["P + land"]),
        ("all_data", "All seismic and geodetic data", "g", shares["All data"]),
    ):
        for nw, count in ((4, "four"), (8, "eight")):
            case = f"{dataset}_{nw}_windows"
            letter = chr(ord(first) + int(nw == 8))
            title = f"({letter}) {label}, {count} windows"
            panels.append((title, load(case), baseline if nw == 4 else None, float(f"{fits[case]:.6g}")))
    fig, axs = plt.subplots(4, 2, figsize=(hs.WIDTH, 7.6), sharex=True, layout="constrained")
    bins = np.arange(0.0, 28.01, 1.0)
    ymax = 0.0
    for ax, (title, dat, base4, alt) in zip(axs.ravel(), panels):
        for test, colour, ls, alpha in (("null", hs.NAVY, "-", 0.22), ("reverse", hs.TEAL, (0, (5.0, 2.0)), 0.18)):
            h, _ = np.histogram(np.clip(dat[test], bins[0], bins[-1] - 1e-9), bins=bins, density=True)
            ax.stairs(h, bins, fill=True, color=colour, alpha=alpha, linewidth=0)
            ax.stairs(h, bins, color=colour, linestyle=ls, linewidth=0.9)
            ymax = max(ymax, h.max())
        ax.axvline(np.median(dat["reverse"]), color=hs.TEAL, linestyle=(0, (5.0, 1.5, 1.5, 1.5)), linewidth=1.1)
        ax.axvline(dat["null_noiseless"], color=hs.SLATE, linestyle=(0, (1.6, 1.6)), linewidth=1.0)
        if base4 is not None:
            ax.axvline(base4, color=hs.WINE, linewidth=1.4)
        if alt is not None:
            ax.axvline(alt, color=hs.OCHRE, linestyle=(0, (1.0, 1.2)), linewidth=1.5)
        ref = base4 if base4 is not None else alt
        p = float(np.mean(dat["null"] >= ref))
        med = float(np.median(dat["null"]))
        ptxt = f"$P < {1.0 / len(dat['null']):.3f}$" if p == 0.0 else f"$P = {p:.2f}$"
        hs.panel(ax, f"{title}\nnull median {med:.1f}\\%, {ptxt}")
    for ax in axs.ravel():
        ax.set_ylim(0.0, 1.08 * ymax)
        ax.set_xlim(0.0, 28.0)
    for ax in axs[-1]:
        ax.set_xlabel(r"Moment south of $5^\circ$N (\%)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Probability density")
    handles = [
        Patch(facecolor=hs.NAVY, alpha=0.35, edgecolor=hs.NAVY, label=r"Null test (no slip south of $5^\circ$N)"),
        Patch(facecolor=hs.TEAL, alpha=0.3, edgecolor=hs.TEAL, linestyle="--", label=r"Reverse test (12\% south)"),
        Line2D([], [], color=hs.WINE, linewidth=1.4, label="Four-window baseline"),
        Line2D([], [], color=hs.OCHRE, linestyle=(0, (1.0, 1.2)), linewidth=1.5, label="Extended-operator / 8-window fit"),
        Line2D([], [], color=hs.TEAL, linestyle=(0, (5.0, 1.5, 1.5, 1.5)), linewidth=1.1, label="Reverse-test median"),
        Line2D([], [], color=hs.SLATE, linestyle=(0, (1.6, 1.6)), linewidth=1.0, label="Noiseless null"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False)
    out = FIG_OUT / "fig_nulltest.pdf"
    hs.save(fig, out)
    plt.close(fig)
    print("written", out)


if __name__ == "__main__":
    main()
