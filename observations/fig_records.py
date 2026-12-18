# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Sea level on each sensor clock with first-lobe and six-hour extrema."""

from pathlib import Path
import sys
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


PICKS = pd.read_csv(RES / "picks.csv").set_index(["code", "sensor"])
DATA = pd.read_csv(RES / "records.csv")


def mark(ax, x, y, shape, color):
    ax.plot(x, y, marker=shape, ms=4.1, ls="none", mfc="white", mec=color, mew=1, zorder=5)


def record(ax, key, limits, units=1.0):
    d = DATA[DATA.station == SHORT[key]]
    t = d.time_min.to_numpy()
    w = (t >= limits[0]) & (t <= limits[1])
    unit = "m" if units == 1 else "cm"
    ts = t[w]
    z = d.detided_m.to_numpy()[w] * units
    ax.axhline(0, color=hs.MIST, lw=0.65)
    ax.plot(ts, z, color=hs.NAVY, lw=0.85)
    p = PICKS.loc[tuple(key.rsplit("_", 1))]
    if pd.notna(p.first_extremum_min):
        ax.axvspan(p.arrival_earliest_min, p.arrival_latest_min, color=hs.SAND, zorder=0)
        mark(ax, p.first_extremum_min, p.first_extremum_m * units, "o", hs.TEAL)
    if p.grade != "U" and limits[0] <= p.largest_abs_6h_min <= limits[1]:
        mark(ax, p.largest_abs_6h_min, p.largest_abs_6h_m * units, "D", hs.WINE)
    ax.set_xlim(*limits)
    ax.set_ylabel("Level (" + unit + ")")
    ax.yaxis.set_major_locator(ticker.MaxNLocator(4))


def records():
    keys = ["TBSSI_rad", "davo_ra2", "bitu_ras", "KMMSI_rad", "MRTMI_rad", "mala_ra3"]
    fig, axes = plt.subplots(3, 2, figsize=(hs.WIDTH, 5.65), layout="constrained", sharex=True)
    for i, (key, ax) in enumerate(zip(keys, axes.flat)):
        record(ax, key, (-15, 245), 100)
        ax.set_title(f"({chr(97 + i)}) {SHORT[key]}")
        ax.set_xticks([0, 60, 120, 180, 240])
        ax.tick_params(axis="x", labelbottom=i >= 4)
    for ax in axes[-1]:
        ax.set_xlabel("Minutes after earthquake")
    fig.legend(
        handles=[
            Patch(facecolor=hs.SAND, label="Onset bracket"),
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                mfc="white",
                mec=hs.TEAL,
                label="First resolved lobe",
            ),
            Line2D(
                [],
                [],
                ls="",
                marker="D",
                mfc="white",
                mec=hs.WINE,
                label="Largest in six hours",
            ),
        ],
        loc="outside upper center",
        ncol=3,
    )
    hs.save(fig, FIG / "fig_records.pdf")


if __name__ == "__main__":
    records()
    embed_fonts(FIG / "fig_records.pdf")
