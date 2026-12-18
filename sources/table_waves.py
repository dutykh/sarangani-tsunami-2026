# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Feature heights, arrival times and lagged correlations on the instrument clocks."""
from pathlib import Path
import numpy as np
from comparison import compare_features as cf

RESULTS = Path(__file__).resolve().parent / "results"
EARLY = {"observed": "Observed", "USGS_v1": "USGS v1", "KK_USGSGRID": "KK, USGS plane",
         "KK_BEST": "KK, best plane", "KK_S4": "KK, all data"}
FINAL = {"observed": "Observed", "double": "Two faults, joint", "long": "Continued plane, joint",
         "long_north": "Continued plane, north", "KK_USGSGRID": "KK, USGS plane", "USGS_v2": "USGS v2"}
DART = [("DART", "first crest", "DART crest (cm)"), ("DART", "first trough", "DART trough (cm)")]
BITUNG = ("Bitung", "first signed lobe", "Bitung first lobe (m)")
EARLY_ROWS = DART + [
    ("Talengen", "early crest", "Talengen crest (cm)"),
    ("Talengen", "late trough lobe", "Talengen trough (m)"),
    ("Talengen", "late crest lobe", "Talengen crest (m)"),
    ("Davao", "first signed lobe", "Davao first lobe (m)"),
    ("Davao", "late packet trough", "Davao trough (m)"),
    ("Davao", "late packet crest", "Davao crest (m)"),
    BITUNG,
    ("Bitung", "following opposite lobe", "Bitung next lobe (m)"),
    ("Bitung", "late packet crest", "Bitung crest (m)"),
    ("Bitung", "late packet trough", "Bitung trough (m)"),
]
FINAL_ROWS = DART + [
    ("Talengen", "late trough lobe", "Talengen trough, 16.39 m (m)"),
    ("Harbour", "late trough lobe", "Talengen trough, 6.35 m (m)"),
    ("Talengen", "late crest lobe", "Talengen crest, 16.39 m (m)"),
    ("Davao", "first drawdown window", "Davao first min. (m)"),
    ("Davao", "late packet crest", "Davao late crest (m)"),
    BITUNG,
    ("Bitung", "late packet crest", "Bitung late crest (m)"),
]


def height(waves, model, site, feature):
    if site == "Harbour" and model == "KK_USGSGRID":
        return ""
    station = "Talengen" if site == "Harbour" else site
    h = 240 if station == "Davao" and feature.startswith("late") else 180
    loc = station if model == "observed" else site
    curve = waves[f"{model}_{loc}_{h}"]
    t = cf.minutes(h)
    if model == "KK_S4" and station == "Bitung" and feature == "late packet trough":
        # The article follows this lobe just past the end of the 80–115 min scoring window.
        val, at = cf.extremum(curve, t, 115, 118, -1)
    else:
        val, at = cf.features(station, curve, t, h)[feature]
    if feature == "early crest":
        return f"{100*val:+.1f} ({at:.1f})"
    scale = 100 if station == "DART" else 1
    return f"{scale*val:+.3f} ({at:.1f})"


def correlation(waves, model, site):
    if model == "observed":
        return ""
    lag, best, zero, _ = cf.best_offset(waves[f"observed_{site}_180"], waves[f"{model}_{site}_180"],
                                        cf.minutes(180), *cf.OFFSET_WINDOWS[site])
    shift = f"{lag:+d}" if lag else "0"
    return f"{zero:.2f}, {best:.2f} ({shift})"


def table(waves, name, rows, models):
    out = [["Feature", *models.values()]]
    for site, feature, label in rows:
        out.append([label] + [height(waves, m, site, feature) for m in models])
    if name == "finalrecords":
        for s in cf.STATIONS:
            out.append([f"Corr., {s}"] + [correlation(waves, m, s) for m in models])
    widths = [max(map(len, col)) for col in zip(*out)]
    text = "\n".join("  ".join(x.ljust(w) for x, w in zip(row, widths)).rstrip() for row in out)
    print(text)
    (RESULTS / f"table_{name}.txt").write_text(text + "\n")
    return out


if __name__ == "__main__":
    with np.load(RESULTS / "matched.npz") as waves:
        table(waves, "threesources", EARLY_ROWS, EARLY)
        table(waves, "finalrecords", FINAL_ROWS, FINAL)
