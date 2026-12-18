# Author: Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Compare the two NOAA plot21416.m filters on short and extended records of DART 52405."""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

HERE = Path(__file__).resolve().parent
DATA = HERE / "records" / "dart"
ORIGIN = datetime(2026, 6, 7, 23, 37, 41, tzinfo=timezone.utc)


def residuals(y):
    nyquist = .5 / 60
    low = 1 / (48510 / 2)
    b, a = butter(4, [low/nyquist, .8*nyquist/nyquist], btype="bandpass")
    bp = filtfilt(b, a, y)
    b, a = butter(4, 3*low/nyquist)
    return bp, y - filtfilt(b, a, y)


def main():
    d = np.loadtxt(DATA / "52405_2026.txt")
    t = np.array([(datetime(*map(int, r[:6]), tzinfo=timezone.utc)-ORIGIN).total_seconds() for r in d])
    kind, h = d[:, 6].astype(int), d[:, 7]
    ok = h < 9000
    t, kind, h = t[ok], kind[ok], h[ok]
    i = np.lexsort((-kind, t))
    t, k = np.unique(t[i], return_index=True)
    kind, h = kind[i[k]], h[i[k]]
    event = kind >= 2
    a = np.arange(t[event][0], t[event][-1]+1, 60.)
    band, low = residuals(np.interp(a, t[event], h[event]))
    b = np.arange(-2*86400, 2*86400, 60.)
    use = np.abs(t) < 2.2*86400
    extended = residuals(np.interp(b, t[use], h[use]))
    bp, lp = [np.interp(a, b, z) for z in extended]
    minutes, earlier = np.loadtxt(DATA / "DART52405_figure_data.csv", delimiter=",", skiprows=1,
                                  usecols=(2, 7), unpack=True)
    window = (a > 60*60) & (a < 200*60)
    print("Method                 crest (cm)  trough (cm)  correlation with four-day LP subtraction")
    for name, y in (("Event LP subtraction", low), ("Event bandpass", band),
                    ("Four-day LP subtraction", lp), ("Four-day bandpass", bp),
                    ("Additional 7 min filter", np.interp(a/60, minutes, earlier)/100)):
        crest = y[(a > 85*60) & (a < 95*60)].max()*100
        trough = y[(a > 95*60) & (a < 102*60)].min()*100
        print(f"{name:<24} {crest:+7.2f}     {trough:+7.2f}       {np.corrcoef(y[window], lp[window])[0,1]:.4f}")
    recomputed = np.column_stack([a/60, lp*100, bp*100])
    ref = np.loadtxt(DATA / "52405_noaa_LPsubtract_1min.txt")
    # Direct-form filtering of the full water column is sensitive to roundoff.
    print(f"Maximum residual difference {np.max(abs(recomputed[:, 1:] - ref[:, 1:])):.6g} cm")
    np.testing.assert_allclose(recomputed[:, 0], ref[:, 0], atol=.000051, rtol=0.)
    np.testing.assert_allclose(recomputed[:, 1:], ref[:, 1:], atol=.0001, rtol=0.)
    output = HERE.parent / "results"
    output.mkdir(exist_ok=True)
    np.savetxt(output / "dart_filters.csv", recomputed, fmt="%.4f", delimiter=",",
               header="time_min,LPsubtract_cm,bandpass_cm", comments="")


if __name__ == "__main__":
    main()
