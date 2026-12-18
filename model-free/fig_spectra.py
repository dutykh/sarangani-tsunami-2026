# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Event and quiet spectra and their ratio for three coastal records and DART 52405."""

from pathlib import Path
import sys
import numpy as np
import matplotlib
from matplotlib import font_manager

# The installed Latin Modern family includes several optical sizes under one family name.
# Select the original design size independently of font discovery order.
font_manager.fontManager.ttflist.sort(key=lambda f: Path(f.fname).name != "lmroman10-regular.otf")
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "style"))
import house_style as hs

RES = Path(__file__).resolve().parent / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

import subprocess
from tempfile import TemporaryDirectory
from matplotlib import ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import pandas as pd

hs.configure(family="latin-modern", usetex=False)
SHORT = {
    "TBSSI_rad": "Talengen",
    "davo_ra2": "Davao",
    "bitu_ras": "Bitung",
    "KMMSI_rad": "Kema",
    "MRTMI_rad": "Bere-Bere",
    "mala_ra3": "Malakal",
    "DART52405": "DART 52405",
}
CENTRES = ["TBSSI_rad", "bitu_ras", "davo_ra2"]


def embed_fonts(path):
    # Cairo embeds Latin Modern CFF subsets with the matching PDF font subtype.
    with TemporaryDirectory(dir=path.parent, prefix=".embed-") as tmp:
        target = Path(tmp) / path.name
        result = subprocess.run(
            ["pdftocairo", "-pdf", str(path), str(target)],
            check=True,
            capture_output=True,
            text=True,
        )
        warnings = [
            line
            for line in result.stderr.splitlines()
            if "Mismatch between font type and embedded font file" not in line
        ]
        if warnings:
            print(*warnings, file=sys.stderr, sep="\n")
        target.replace(path)


def curves(ax, ar, key):
    if key == "DART52405":
        f = pd.read_csv(RES / "dart_burst_spectrum.csv")
        p, b, e, r = (f[c] for c in ["period_min", "bg_m2_min", "event_m2_min", "ratio"])
    else:
        f = pd.read_csv(RES / (key + ".csv"))
        p, b, e, r = (f[c] for c in ["period_min", "background_240", "event_240", "ratio_240"])
    for a in (ax, ar):
        a.axvspan(12, 16, color=hs.SAND, zorder=0)
        a.set_xscale("log")
        a.set_xlim(5, 75)
        a.set_xticks([6, 10, 15, 25, 40, 70])
        a.xaxis.set_major_formatter(ticker.ScalarFormatter())
        a.xaxis.set_minor_locator(ticker.NullLocator())
        a.set_yscale("log")
        a.yaxis.set_minor_formatter(ticker.NullFormatter())
    for v, color, style in [(e, hs.NAVY, "-"), (b, hs.WINE, "--")]:
        ax.plot(p, v.where(v > 0), color=color, ls=style, lw=1)
    ar.axhline(1, color=hs.SLATE, ls=":", lw=0.7)
    ar.plot(p, r.where(r > 0), color=hs.TEAL, lw=1)
    if not (np.isfinite(e) & (e > 0)).any():
        ax.set_ylim(1e-5, 1)
    if not (np.isfinite(r) & (r > 0)).any():
        ar.set_ylim(0.1, 10)
    ax.set_ylabel("PSD (m² min)")
    ar.set_ylabel("Power ratio")


def spectra():
    fig, axs = plt.subplots(4, 2, figsize=(hs.WIDTH, 7), layout="constrained")
    for i, key in enumerate(CENTRES + ["DART52405"]):
        ax, ar = axs[i]
        curves(ax, ar, key)
        ax.set_title("(" + chr(97 + 2 * i) + ") " + SHORT[key])
        ar.set_title("(" + chr(98 + 2 * i) + ") " + SHORT[key])
    for ax in axs[-1]:
        ax.set_xlabel("Period (min)")
    fig.legend(
        handles=[
            Line2D([], [], color=hs.NAVY, label="Tsunami window"),
            Line2D([], [], color=hs.WINE, ls="--", label="Quiet window"),
            Patch(facecolor=hs.SAND, label="12–16 min"),
        ],
        loc="outside upper center",
        ncol=3,
    )
    hs.save(fig, FIG / "fig_spectra.pdf")


if __name__ == "__main__":
    spectra()
    embed_fonts(FIG / "fig_spectra.pdf")
