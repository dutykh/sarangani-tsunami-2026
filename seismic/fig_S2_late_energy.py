# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""P waveforms, moment constraint and held-out station gains."""

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from files import DATA, records

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "style"))
import house_style as hs

FIG_OUT = ROOT / "figures"


def main():
    with np.load(DATA / "p_traces.npz") as traces:
        t, sta22 = traces["time_s"], list(traces["station"])
        nt = len(t)
        dt, p_full, p_north, p_south = [traces[k].ravel() for k in ("observed", "full", "north", "south")]
    stations = {r["station"]: r for r in records(DATA / "teleseismic_stations.csv")}
    sta_rows = [dict(station=st, azimuth_deg=int(stations[st]["azimuth_deg"]),
                     vr_full=float(stations[st]["VR_extended_plane"]),
                     vr_north=float(stations[st]["VR_ended_at_5N"]),
                     dvr_cv=float(stations[st]["left_out_gain"])) for st in sta22]
    sweep_rows = [{k: float(v) for k, v in r.items()} for r in records(DATA / "moment_constraint_full.csv")]
    hs.configure(family="latin-modern", base=8.0)
    chosen = ["YAK", "MA2", "PET", "MIDW", "TARA", "SNZO", "DRV", "LVZ"]
    fig = plt.figure(figsize=(hs.WIDTH, 6.9), layout="constrained")
    sf_top, sf_bot = fig.subfigures(2, 1, height_ratios=[1.42, 1.0])
    wave_axes = sf_top.subplots(2, 4, sharex=True, sharey=True).ravel()
    for k, (ax, st) in enumerate(zip(wave_axes, chosen)):
        idx = sta22.index(st)
        sl = slice(idx * nt, (idx + 1) * nt)
        row = sta_rows[idx]
        d_i = dt[sl]
        sc = float(np.max(np.abs(d_i)))
        ax.axvspan(60.0, 78.0, color=hs.SAND, alpha=0.85, zorder=0)
        ax.plot(t, d_i / sc, color=hs.INK, lw=0.85, zorder=3)
        ax.plot(t, p_full[sl] / sc, color=hs.NAVY, lw=0.85, zorder=4)
        ax.plot(t, p_north[sl] / sc, color=hs.WINE, ls=(0, (4.0, 1.8)), lw=0.85, zorder=4)
        ax.plot(t, p_south[sl] / sc, color=hs.OCHRE, lw=0.95, zorder=5)
        ax.set_xlim(0.0, 140.0)
        ax.set_ylim(-1.18, 1.18)
        ax.set_yticks([])
        hs.panel(ax, f"({chr(97 + k)}) {st}, {row['azimuth_deg']}$^\\circ$\nVR {row['vr_full']:.2f}/{row['vr_north']:.2f}")
        if k >= 4:
            ax.set_xlabel("Time (s)")
    wave_axes[0].set_ylabel("Norm. P")
    wave_axes[4].set_ylabel("Norm. P")

    # Bottom-left: moment constraint trade-off
    ax_m, ax_az = sf_bot.subplots(1, 2)
    mws = np.array([r["Mw"] for r in sweep_rows])
    s5s = np.array([r["south_percent"] for r in sweep_rows])
    vrts = np.array([r["VR_teleseismic"] for r in sweep_rows])
    vris = np.array([r["VR_radar"] for r in sweep_rows])
    ax_m.plot(mws, s5s, color=hs.NAVY, lw=1.2, marker="o", ms=3.8, mfc="white", label=r"South of $5^\circ$N (\%)")
    ax_m.axvline(7.79, color=hs.SLATE, ls=(0, (1.6, 1.6)), lw=0.9)
    ax_m.text(7.793, 11.5, "GCMT", fontsize=7.0, color=hs.SLATE, va="top", ha="left")
    ax_m.set_xlabel(r"Model $M_w$ (vector slip)")
    ax_m.set_ylabel(r"Moment south of $5^\circ$N (\%)", color=hs.NAVY)
    ax_m.set_ylim(0.0, 16.0)
    ax_m2 = ax_m.twinx()
    ax_m2.spines["top"].set_visible(False)
    ax_m2.spines["right"].set_visible(True)
    ax_m2.spines["right"].set_color(hs.WINE)
    ax_m2.spines["right"].set_linewidth(0.7)
    ax_m2.plot(mws, vrts, color=hs.WINE, ls=(0, (5.0, 2.0)), lw=1.1, marker="s", ms=3.5, mfc="white", label="Teleseismic VR")
    ax_m2.plot(mws, vris, color=hs.TEAL, ls=(0, (1.6, 1.6)), lw=1.1, marker="^", ms=3.8, mfc="white", label="InSAR VR")
    ax_m2.set_ylabel("Variance reduction", color=hs.WINE)
    ax_m2.set_ylim(0.50, 1.02)
    hs.panel(ax_m, "(i) Moment constraint trade-off")

    # Bottom-right: LOSO CV gain vs azimuth
    azs = np.array([r["azimuth_deg"] for r in sta_rows])
    dv_cv = np.array([r["dvr_cv"] for r in sta_rows])
    ax_az.axhline(0.0, color=hs.SLATE, lw=0.7, ls=(0, (1.6, 1.6)))
    pos = dv_cv >= 0
    ax_az.vlines(azs[pos], 0.0, dv_cv[pos], color=hs.NAVY, lw=1.1)
    ax_az.vlines(azs[~pos], 0.0, dv_cv[~pos], color=hs.WINE, lw=1.1)
    ax_az.scatter(azs[pos], dv_cv[pos], s=18, facecolors="white", edgecolors=hs.NAVY, linewidths=0.9, zorder=4)
    ax_az.scatter(azs[~pos], dv_cv[~pos], s=18, facecolors="white", edgecolors=hs.WINE, linewidths=0.9, zorder=4)
    for tag, dx, dy in (("MIDW", 6, 0.002), ("LVZ", -30, -0.008), ("MA2", 6, 0.002)):
        r = next(x for x in sta_rows if x["station"] == tag)
        ax_az.text(r["azimuth_deg"] + dx, r["dvr_cv"] + dy, tag, fontsize=6.8, color=hs.INK)
    ax_az.set_xlim(0.0, 360.0)
    ax_az.set_xticks([0, 90, 180, 270, 360])
    ax_az.set_ylim(-0.06, 0.075)
    ax_az.set_xlabel(r"Station azimuth ($^\circ$)")
    ax_az.set_ylabel(r"Left-out $\Delta$VR (full $-$ north)")
    hs.panel(ax_az, f"(j) Left-out station gain ({sum(dv_cv > 0)} of {len(dv_cv)} positive)")

    handles = [
        Line2D([], [], color=hs.INK, lw=0.9, label="Observed P"),
        Line2D([], [], color=hs.NAVY, lw=0.9, label="Full plane / South share"),
        Line2D([], [], color=hs.WINE, ls=(0, (4.0, 1.8)), lw=0.9, label=r"North of $5^\circ$N / Tele VR"),
        Line2D([], [], color=hs.OCHRE, lw=1.0, label="Southern subfaults"),
        Line2D([], [], color=hs.TEAL, ls=(0, (1.6, 1.6)), lw=1.1, label="InSAR VR"),
    ]
    sf_top.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False)
    out = FIG_OUT / "fig_S2_late_energy.pdf"
    hs.save(fig, out)
    plt.close(fig)
    print("written", out)


if __name__ == "__main__":
    main()
