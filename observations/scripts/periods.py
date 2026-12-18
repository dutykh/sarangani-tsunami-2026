# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Gap-weighted Hann spectra and a six-radian Morlet amplitude map in physical metres."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from records import RES, CLEAN
import numpy as np
import pandas as pd
from scipy import signal
from scipy.fft import rfft, rfftfreq

PER = np.geomspace(5, 80, 65)
FFT = 1024


def block_psd(t, x, left, right, n):
    take = (t >= left) & (t < right)
    x = x[take]
    vec = []
    taper = signal.windows.hann(n, sym=False)
    for i in range(0, len(x) - n + 1, n // 2):
        y = x[i : i + n]
        mask = np.isfinite(y)
        if mask.mean() < 0.75:
            continue
        w = taper * mask
        val = np.where(mask, y, 0)
        val -= np.sum(w * val) / w.sum()
        vec.append(2 * abs(rfft(val * w, n=FFT)) ** 2 / (w @ w))
    return (np.mean(vec, axis=0) if vec else np.full(FFT // 2 + 1, np.nan)), len(vec)


def wave(t, x):
    good = np.isfinite(x)
    y = np.where(good, x, 0)
    take = (t >= -90) & (t <= 720)
    vals = []
    for period in PER:
        sigma = period * 6 / (2 * np.pi)
        u = np.arange(-np.ceil(3 * sigma), np.ceil(3 * sigma) + 1)
        g = np.exp(-0.5 * (u / sigma) ** 2)
        g /= g.sum()
        osc = np.exp(2j * np.pi * u / period)
        k = g * (osc - np.sum(g * osc))
        den = signal.fftconvolve(good.astype(float), g, mode="same")
        w = 2 * abs(signal.fftconvolve(y, k, mode="same")) / np.maximum(den, 0.001)
        w[den < 0.78] = np.nan
        vals.append(w[take])
    return t[take], np.array(vals)


def peak(f, psd, pr_min, pr_max):
    inside = (f >= 1 / pr_max) & (f <= 1 / pr_min) & np.isfinite(psd)
    if not inside.any():
        return np.nan
    return 1 / f[np.flatnonzero(inside)[np.argmax(psd[inside])]]


def quality(f, bg, pguess, n):
    peaks, _ = signal.find_peaks(bg)
    peaks = peaks[(f[peaks] >= 1 / (pguess * 1.35)) & (f[peaks] <= 1 / (pguess * 0.75))]
    if not len(peaks):
        return (np.nan,) * 4
    i = peaks[np.argmax(bg[peaks])]
    below = np.flatnonzero(bg[:i] < bg[i] / 2)
    above = np.flatnonzero(bg[i + 1 :] < bg[i] / 2) + i + 1
    if not len(below) or not len(above):
        return (1 / f[i], np.nan, np.nan, np.nan)
    a, b = below[-1], above[0]
    fl = np.interp(bg[i] / 2, bg[a : a + 2], f[a : a + 2])
    fr = np.interp(bg[i] / 2, bg[b - 1 : b + 1][::-1], f[b - 1 : b + 1][::-1])
    return 1 / f[i], fr - fl, f[i] / (fr - fl), (fr - fl) / (1.5 / n)


def main():
    specdir = RES / "spectra"
    wavdir = RES / "wavelets"
    specdir.mkdir(exist_ok=True)
    wavdir.mkdir(exist_ok=True)
    summ = []
    pack = []
    targets = sys.argv[1:]
    inventory = pd.read_csv(RES / "sensor_inventory.csv").set_index(["code", "sensor"])
    f = rfftfreq(FFT, 1)
    sel = (f > 1 / 90) & (f < 1 / 4)
    for path in sorted(CLEAN.glob("*.csv.gz")):
        key = path.name.split(".")[0]
        code, sn = key.rsplit("_", 1)
        if targets and code not in targets:
            continue
        if (code, sn) not in inventory.index:
            continue
        dt = inventory.loc[(code, sn), "dt_min"]
        d = pd.read_csv(path)
        t = d.minute.to_numpy()
        x = d.residual_m.to_numpy()
        extra = dict(code=code, sensor=sn)
        start = max(-6 * 1440, t.min())
        end = min(720, t.max())
        spec = pd.DataFrame({"period_min": 1 / f[sel]})
        for n in [180, 240, 360]:
            bg, nb = block_psd(t, x, start, 0, n)
            ev, ne = block_psd(t, x, 0, end, n)
            six, ns = block_psd(t, x, 0, 360, n)
            ratio = np.divide(ev, bg, out=np.full_like(bg, np.nan), where=bg > 0)
            # Frequencies above the native Nyquist are excluded; interpolated samples never define an independent higher-frequency measurement.
            invalid = f >= 0.5 / dt
            for arr in (bg, ev, six, ratio):
                arr[invalid] = np.nan
            for col, arr in [
                ("background", bg),
                ("event", ev),
                ("ratio", ratio),
                ("event_6h", six),
            ]:
                spec[f"{col}_{n}"] = arr[sel]
            for band, p0 in [("short", 14), ("long", 26)]:
                lo, hi = (8, 19) if band == "short" else (19, 40)
                p, dw, q, res = quality(f, bg, p0, n)
                sm = sel & (f >= 1 / hi) & (f < 1 / lo) & np.isfinite(ratio)
                summ.append(
                    dict(
                        **extra,
                        window_min=n,
                        band=band,
                        bg_windows=nb,
                        event_windows=ne,
                        six_hour_windows=ns,
                        event_peak_min=peak(f, ev, lo, hi),
                        ratio_peak_min=peak(f, ratio, lo, hi),
                        median_ratio=np.median(ratio[sm]) if sm.any() else np.nan,
                        bg_peak_min=p,
                        halfpower_width_per_min=dw,
                        apparent_Q=q,
                        width_over_Hann_bandwidth=res,
                        width_status=(
                            "unmeasured"
                            if not np.isfinite(q)
                            else "broad or merged"
                            if q < 2
                            else "near window resolution"
                            if res < 2
                            else "apparent width, inspect neighboring peaks"
                        ),
                    )
                )
        spec.to_csv(specdir / (key + ".csv.gz"), index=False, float_format="%.7g")
        te, w = wave(t, x)
        w[PER <= 2 * dt] = np.nan
        np.savez_compressed(
            wavdir / (key + ".npz"),
            minute=te,
            period_min=PER,
            amplitude_m=w.astype("float32"),
        )
        for a, b in [
            (20, 55),
            (35, 75),
            (55, 85),
            (80, 115),
            (90, 130),
            (100, 180),
            (120, 205),
            (180, 300),
        ]:
            z = (te >= a) & (te <= b)
            inside = (PER >= 8) & (PER <= 45)
            ww = w[:, z]
            count = np.isfinite(ww).sum(axis=1)
            rms = np.sqrt(np.nansum(ww**2, axis=1) / np.maximum(count, 1))
            rms[count < (b - a) * 0.5] = np.nan
            if np.isfinite(rms[inside]).any():
                i = np.flatnonzero(inside)[np.nanargmax(rms[inside])]
                pack.append(
                    dict(
                        **extra,
                        start_min=a,
                        end_min=b,
                        ridge_min=PER[i],
                        rms_band_amplitude_m=rms[i],
                    )
                )
    pd.DataFrame(summ).to_csv(RES / "periods.csv", index=False, float_format="%.5g")
    pd.DataFrame(pack).to_csv(RES / "packets.csv", index=False, float_format="%.5g")


if __name__ == "__main__":
    main()
