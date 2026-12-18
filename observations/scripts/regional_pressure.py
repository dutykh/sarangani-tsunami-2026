# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Test non-52405 bottom-pressure returns inside the regional search for an identifiable later wave."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import signal
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from records import ROOT, RES, ORIGIN, mad
from dart import read
from periods import wave, PER


def main():
    (RES / "wavelets").mkdir(parents=True, exist_ok=True)
    summary = []
    bands = []
    for key in ("21420", "56003"):
        d = read(ROOT / "data/ndbc" / (key + ".txt"))
        d = d[d.m < 9000].copy()
        d["minute"] = (d.utc - ORIGIN).dt.total_seconds() / 60
        z = d[d.typ == 1].set_index("utc").m
        fine = d[(d.typ == 2) & (d.utc.dt.second == 0)].set_index("utc").m
        combined = fine.combine_first(z)
        grid = pd.date_range(combined.index.min(), combined.index.max(), freq="min")
        t = (grid - ORIGIN).total_seconds().to_numpy() / 60
        raw = combined.reindex(grid)
        interp = np.interp(t, (combined.index - ORIGIN).total_seconds() / 60, combined)
        if fine.empty:
            sample = 15.0
            use = grid.minute % 15 == 0
            lo, hi = 180, 720
        else:
            sample = 1.0
            use = grid.isin(fine.index)
            lo, hi = 175, 260
        table = pd.DataFrame(dict(utc=grid[use], minute=t[use], raw_m=raw.to_numpy()[use]))
        bs = []
        for sigma in (20, 30, 45):
            resid = interp - gaussian_filter1d(interp, sigma=sigma)
            y = resid[use]
            if sample == 1:
                y = signal.sosfiltfilt(signal.butter(4, 2 / 6, output="sos"), y)
            y -= np.median(y[(t[use] > -85) & (t[use] < -8)])
            table[f"gaussian{sigma}_residual_m"] = y
            bg = (
                (t[use] >= -85) & (t[use] <= -8)
                if sample == 1
                else (t[use] >= -6 * 1440) & (t[use] < 0)
            )
            ev = (t[use] >= lo) & (t[use] < hi)
            p = np.flatnonzero(ev)[np.argmax(abs(y[ev]))]
            sigma_m = mad(y[bg])
            summary.append(
                dict(
                    station=key,
                    gaussian_sigma_min=sigma,
                    cadence_min=sample,
                    window_start_min=lo,
                    window_end_min=hi,
                    quiet_robust_sd_m=sigma_m,
                    event_rms_m=np.sqrt(np.mean(y[ev] ** 2)),
                    quiet_rms_m=np.sqrt(np.mean(y[bg] ** 2)),
                    max_abs_signed_m=y[p],
                    max_abs_min=t[use][p],
                )
            )
            bs.append(y)
        periods = [(7, 24), (8, 28), (10, 30), (6, 36)] if sample == 1 else [(45, 120)]
        u = table.minute.to_numpy()
        raw = table.raw_m.to_numpy()
        for shorter, longer in periods:
            sos = signal.butter(
                3,
                [2 * sample / longer, 2 * sample / shorter],
                btype="bandpass",
                output="sos",
            )
            band = signal.sosfiltfilt(sos, raw - raw.mean())
            table[f"band_{shorter}_{longer}_m"] = band
            bg = (u >= -79) & (u <= -15) if sample == 1 else (u >= -6 * 1440) & (u < 0)
            ev = (u >= 175) & (u <= 248) if sample == 1 else (u >= 180) & (u < 720)
            ii = np.flatnonzero(ev)
            pk = ii[np.argmax(band[ii])]
            lo = ii[np.argmin(band[ii])]
            entry = dict(
                station=key,
                short_min=shorter,
                long_min=longer,
                quiet_sd_m=band[bg].std(),
                quiet_peak_m=np.max(abs(band[bg])),
                rms_ratio=band[ev].std() / band[bg].std(),
                crest_min=u[pk],
                crest_m=band[pk],
                trough_min=u[lo],
                trough_m=band[lo],
            )
            if sample == 1:
                p = np.flatnonzero((u > 200) & (u < 210))
                k = p[np.argmax(band[p])]
                entry.update(
                    first_distinguishable_crest_m=band[k],
                    first_distinguishable_crest_min=u[k],
                )
                q = np.flatnonzero((u > 208) & (u < 218))
                k = q[np.argmin(band[q])]
                entry.update(preceding_trough_m=band[k], preceding_trough_min=u[k])
            bands.append(entry)
        table.to_csv(RES / f"dart_{key}_regional.csv.gz", index=False, float_format="%.6f")
        u = table.minute.to_numpy()
        y = bs[1]
        series = []
        pairs = [(-93, 77), (175, 77)] if sample == 1 else [(-6 * 1440, 6 * 1440), (0, 720)]
        for start, span in pairs:
            w = (u >= start) & (u < start + span)
            nperseg = 77 if sample == 1 else 24
            f, psd = signal.welch(
                y[w],
                fs=1 / sample,
                nperseg=nperseg,
                nfft=512,
                noverlap=nperseg // 2,
                detrend="linear",
                window="hann",
            )
            series.append(psd)
        ok = (f > 1 / 180) & (f < min(1 / 4, 0.5 / sample))
        pd.DataFrame(
            dict(
                period_min=1 / f[ok],
                background_m2_min=series[0][ok],
                event_m2_min=series[1][ok],
                ratio=series[1][ok] / series[0][ok],
            )
        ).to_csv(RES / f"dart_{key}_regional_spectrum.csv", index=False, float_format="%.7g")
        if sample == 1:
            mask = ((u > 0) & (u < 65)) | ((u > 81) & (u < 110))
            te, ww = wave(u, np.where(mask, np.nan, y))
            np.savez_compressed(
                RES / "wavelets" / "DART21420.npz",
                minute=te,
                period_min=PER,
                amplitude_m=ww.astype("float32"),
            )
    pd.DataFrame(bands).to_csv(RES / "regional_pressure_bands.csv", index=False, float_format="%.7f")
    print(pd.DataFrame(bands).round(5).to_string(index=False))
    df = pd.DataFrame(summary)
    df.to_csv(RES / "regional_pressure.csv", index=False, float_format="%.6f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
