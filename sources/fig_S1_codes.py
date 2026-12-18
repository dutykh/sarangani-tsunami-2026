# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""USGS v2 waveforms in JAGURS, COMCOT and GeoClaw."""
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


DART_DELAY = 0.947  # minutes
PANELS = [  # (title, COMCOT index, GeoClaw id, observed file, ylim)
    ("DART 52405 (cm)", 5, 5, "dart", (-1.2, 1.2)),
    ("Talengen", 1, 1, "TBSSI_rad", (-1.0, 1.0)),
    ("Davao", 2, 2, "davo_ra2", (-0.8, 0.8)),
    ("Bitung", 3, 3, "bitu_ras", (-0.5, 0.5)),
    ("Kema", 4, 4, "KMMSI_rad", (-0.3, 0.3)),
    ("Kalamansig", 8, 12, None, (-0.5, 0.5)),
    ("Zamboanga", 10, 14, None, (-0.15, 0.15)),
    ("Mati", 11, 15, None, (-0.25, 0.25)),
]


def main():
    jag = np.load(DATA / "codes_jagurs.npz")
    ext = np.load(DATA / "codes_external.npz")
    hs.configure(family="latin-modern")
    fig, axes = plt.subplots(4, 2, figsize=(hs.WIDTH, 7.4), sharex=False)
    def line(k, lw):
        st = {key: v for key, v in hs.series(k).items() if not key.startswith("marker") and key not in ("mfc", "mec", "mew", "ms")}
        st.update(lw=lw, marker=None)
        return st
    styles = {
        "JAGURS, six grids": line(0, 1.0),
        "JAGURS, two outer grids": line(2, 0.8),
        "COMCOT, two grids": line(1, 0.8),
        "GeoClaw": line(3, 0.8),
        "record": dict(color=hs.SLATE, lw=0.6),
    }
    handles = {}
    for k, (ax, (title, ic, ig, obs, ylim)) in enumerate(zip(axes.ravel(), PANELS)):
        scale = 100.0 if title.startswith("DART") else 1.0
        delay = DART_DELAY if scale > 1 else 0.
        times = jag["time_s"] / 60 + delay
        series = [
            ("JAGURS, six grids", times, jag[f"six_{ic}_m"] * scale),
            ("JAGURS, two outer grids", times, jag[f"two_{ic}_m"] * scale),
            ("COMCOT, two grids", ext["time_s"] / 60 + delay, ext[f"static_{ic}_m"] * scale),
        ]
        if f"geo_{ic}_s" in ext:
            series.append(("GeoClaw", ext[f"geo_{ic}_s"] / 60 + delay, ext[f"geo_{ic}_m"] * scale))
        if obs is not None:
            h, = ax.plot(ext[f"obs_{ic}_min"], ext[f"obs_{ic}_m"] * scale, **styles["record"])
            handles["record"] = h
        for label, t, z in series:
            h, = ax.plot(t, z, **styles[label])
            handles[label] = h
        ax.set_xlim((60, 140) if scale > 1 else (0, 240))
        ax.set_ylim(*ylim)
        hs.panel(ax, f"({'abcdefgh'[k]}) {title}")
        if k % 2 == 0:
            ax.set_ylabel(r"$\eta$ (m)" if scale == 1 else r"$\eta$ (cm)")
        if k >= 6:
            ax.set_xlabel(r"$t$ (min)")
    order = ["record", "JAGURS, six grids", "JAGURS, two outer grids", "COMCOT, two grids", "GeoClaw"]
    present = [n for n in order if n in handles]
    hs.legend_outside(fig, where="upper", ncol=3, handles=[handles[n] for n in present], labels=present)
    hs.save(fig, FIG_OUT / "fig_S1_codes.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
