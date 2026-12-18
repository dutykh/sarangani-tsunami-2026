# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Gauge maxima and surveyed run-ups along the western coasts."""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "style"))
import house_style as hs


def make_nearfield():
    with (HERE / "data/nearfield_maxima.csv").open() as table:
        rows = list(csv.DictReader(table))
    earlier = {"USGS v1", "USGS v2", "KK on USGS plane", "KK best plane", "KK all data"}
    joint = {"two faults, land and sea", "A.R.'s plane, land, sea and regional", "A.R.'s plane, north only"}
    gauges = [
        ("Kiamba gauge (model point of A.R.)", "Kiamba"),
        ("Maasim gauge (PHIVOLCS, NCEI position)", "Maasim"),
        ("Kalamansig gauge (PHIVOLCS, NCEI position)", "Kalaman-\nsig, P."),
        ("Kalamansig gauge (NAMRIA crest)", "Kalaman-\nsig, N."),
    ]
    runups = [
        ("Kinodalan, Lebak (run-up, 16 m inland)", "Kinodalan"),
        ("Santa Clara, Kalamansig (run-up, 163 m inland)", "Santa\nClara"),
        ("Tibpuan, Lebak (run-up, 14 m inland)", "Tibpuan"),
        ("Lanzones, Lebak (run-up, 15 m inland)", "Lanzones"),
        ("Salaman, Lebak (run-up, 18 m inland)", "Salaman"),
        ("San Roque, Palimbang (run-up, 9 m inland)", "San\nRoque"),
        ("Palimbang (run-up, position approximate)", "Palimbang"),
    ]
    hs.configure(family="latin-modern")
    fig, axes = plt.subplots(1, 2, figsize=(hs.WIDTH, 3.0), gridspec_kw=dict(width_ratios=[4, 7]),
                             layout="constrained")
    labels = ["Earlier seismic and geodetic sources (USGS, KK)", "Joint land-and-sea sources"]
    marks = [
        dict(marker="o", ms=4.2, mfc="white", mec=hs.SLATE, mew=0.85, ls="none"),
        dict(marker="D", ms=4.2, mfc="white", mec=hs.NAVY, mew=0.9, ls="none"),
    ]
    handles = {}
    for ax, sites, col in ((axes[0], gauges, "gaugecell_max_2km_m"), (axes[1], runups, "coast_max_3km_m")):
        for i, (site, _short) in enumerate(sites):
            obs = float(next(r["observed_m"] for r in rows if r["site"] == site))
            h = ax.bar(i, obs, width=0.62, color=hs.SAND, edgecolor=hs.INK, linewidth=0.7, zorder=1)
            handles["observed"] = h
            for g, sset, off in ((0, earlier, -0.14), (1, joint, +0.14)):
                vals = [float(r[col]) for r in rows if r["site"] == site and r["source"] in sset
                        and r[col] not in ("", "nan")]
                if vals:
                    hh, = ax.plot(np.full(len(vals), i + off), vals, **marks[g], zorder=3)
                    handles[labels[g]] = hh
        ax.set_xticks(range(len(sites)))
        ax.set_xticklabels([s for _, s in sites], fontsize=6.5)
        ax.set_xlim(-0.6, len(sites) - 0.4)
        ax.set_ylim(0.0, 2.7)
    axes[0].set_ylabel("Largest sea level or run-up (m)")
    hs.panel(axes[0], "(a) Gauges")
    hs.panel(axes[1], "(b) Run-ups of the Moro Gulf coast")
    order = ["observed", *labels]
    names = ["Observed (gauge maximum or run-up)", *labels]
    hs.legend_outside(fig, where="upper", ncol=2, handles=[handles[o] for o in order], labels=names)
    (ROOT / "figures").mkdir(exist_ok=True)
    out = ROOT / "figures" / "fig_S3_nearfield.pdf"
    hs.save(fig, out)
    plt.close(fig)
    print("written", out)


if __name__ == "__main__":
    make_nearfield()
