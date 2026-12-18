# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""The buoy has two disjoint sampling regimes; calculate only supported frequency ratios."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from records import RES
from periods import wave, PER
import numpy as np
import pandas as pd
from scipy import signal

raw = pd.read_csv(RES / "dart_native.csv.gz")
d = pd.read_csv(RES / "dart_cleaned.csv")
t = d.minute.to_numpy()
y = d.sea_level_for_fit_m.to_numpy()
# The preceding six days have 15 min spacing. For comparable spectra on both sides take every 15 minutes and discard invalid blocks; no upsampled quiet sea.
m = raw[(raw.typ == 1) & raw.valid].set_index("utc").m
ev = raw[(raw.typ == 2) & raw.valid & raw.utc.str.endswith(":00")].set_index("utc").m
m = ev.combine_first(m)
m.index = pd.to_datetime(m.index)
grid = pd.date_range("2026-06-01", "2026-06-09", freq="15min")
z = m.reindex(grid).to_numpy()
tt = ((grid - pd.Timestamp("2026-06-07 23:37:42")).total_seconds() / 60).to_numpy()
blocks = []
for label, lo, hi in [("background", -6 * 1440, 0), ("event", 0, 720)]:
    v = z[(tt >= lo) & (tt < hi)]
    P = []
    for i in range(0, len(v) - 16 + 1, 8):
        v0 = v[i : i + 16]
        if np.isfinite(v0).all():
            f, p = signal.periodogram(v0, fs=1 / 15, window="hann", detrend="linear", nfft=64)
            P.append(p)
    blocks.append(np.mean(P, axis=0) if P else np.full(33, np.nan))
q = (f > 0) & (1 / np.maximum(f, 0.0001) <= 120) & (1 / np.maximum(f, 0.0001) > 30)
pd.DataFrame(
    {
        "period_min": 1 / f[q],
        "bg_m2_min": blocks[0][q],
        "event_m2_min": blocks[1][q],
        "ratio": blocks[1][q] / blocks[0][q],
    }
).to_csv(RES / "dart_coarse_spectrum.csv", index=False, float_format="%.7g")
# The only high-rate quiet interval is 90 minutes. Both windows have the same length and taper; these are single, high-variance periodograms.
spectra = []
for lo in [-97.7, 86.3]:
    z = y[(t >= lo - 0.01) & (t < lo + 90 - 0.01)]
    f, p = signal.periodogram(z, fs=1, window="hann", detrend="linear", nfft=512)
    spectra.append(p)
q = (f > 1 / 70) & (f < 1 / 4)
pd.DataFrame(
    {
        "period_min": 1 / f[q],
        "bg_m2_min": spectra[0][q],
        "event_m2_min": spectra[1][q],
        "ratio": spectra[1][q] / spectra[0][q],
    }
).to_csv(RES / "dart_burst_spectrum.csv", index=False, float_format="%.7g")
te, w = wave(t, np.where(d.seismic_window, np.nan, y))
np.savez_compressed(
    RES / "wavelets/DART52405.npz",
    minute=te,
    period_min=PER,
    amplitude_m=w.astype("float32"),
)
