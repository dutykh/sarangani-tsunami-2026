# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Map 30 s reciprocal and 5 s directly propagated waves to the fitting windows."""

import numpy as np
import pandas as pd
from functools import lru_cache
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt
from records import ROOT, GREENS, read, save
from invert import TG

UNITS = ROOT.parent / "unit-sources/data"
SNAP_TIME = np.arange(30.0, 9000.1, 30.0)


def clock_matrix(name, horizon=150, delay=0.94692):
    # Work on the observed minute clock, with a finite 150 min prediction horizon.
    # Include the vertical offset as one more linear column. The same cutouts are applied to every prediction.
    extended = np.round(np.arange(-180, horizon) + 0.3, 2)
    obs = np.eye(horizon)
    x = np.zeros((len(extended), horizon))
    x[180:] = obs
    if name == "DART":

        def filt(t, period):
            return sosfiltfilt(butter(4, 2 / period, output="sos"), t, axis=0)

        padded = np.pad(x, ((180, 180), (0, 0)), mode="reflect")
        u = x - filt(padded, 140)[180:-180]
        ok = ~(((extended >= 0) & (extended < 45)) | ((extended >= 81) & (extended <= 86)))
        u = np.column_stack([np.interp(extended, extended[ok], v[ok]) for v in u.T])
        y = filt(u, 6)
        y -= y[(extended >= 48) & (extended <= 75)].mean(axis=0)
    else:
        clock = read("clock")
        np.testing.assert_array_equal(clock.minute, extended)
        valid = clock[name].values.astype(bool)
        den = gaussian_filter1d(valid.astype(float), 37, mode="constant")
        u = gaussian_filter1d(valid[:, None] * x, 37, axis=0, mode="constant")
        y = x - np.divide(u, den[:, None], where=den[:, None] > 0.01, out=np.zeros_like(u))
    query = extended[180:] - (delay if name == "DART" else 0.0)
    return query * 60.0, y[180:]


@lru_cache(None)
def interpolation(name, horizon=150, delay=0.94692):
    # Normalised windowed sinc on a 30 s grid. Close the last five minutes with a local cubic.
    from scipy.interpolate import CubicSpline

    q, _ = clock_matrix(name, horizon, delay)
    t = SNAP_TIME / 30
    k = q[:, None] / 30.0 - t
    win = np.sqrt(np.maximum(0, 1 - (k / 10.0) ** 2))
    b = np.sinc(k) * np.i0(10.0 * win) * (abs(k) < 10.0)
    inside = (q >= 300) & (q <= SNAP_TIME[-1] - 300)
    b[inside] /= b[inside].sum(axis=1, keepdims=True)
    b[~inside] = CubicSpline(np.r_[0, t], np.vstack([np.zeros((1, len(t))), np.eye(len(t))]))(
        np.maximum(0, q[~inside] / 30)
    )
    return b


def windows(raw, times=None):
    q = read("waves")
    result = []
    for j, name in enumerate(TG):
        r = q[q.station == name]
        clock, op = clock_matrix(name)
        if times is None:
            y = interpolation(name) @ raw[:, j]
        else:
            y = np.column_stack([np.interp(clock, times, v, left=0.0) for v in raw[:, j].T])
        ix = np.floor(r.minute).astype(int)
        np.testing.assert_allclose((op @ np.ones(150))[ix], r.filtered_step, atol=1e-13)
        result.append((op @ y)[ix])
    return np.vstack(result)


def observations():
    """Rebuild the 293 fitted samples and the clock mask from the one-minute sea levels."""
    from decimal import Decimal, ROUND_HALF_UP

    folder = ROOT.parent / "observations/data/sea_level"
    gauge = folder / "coastal_gauges.csv"
    if not gauge.is_file():
        gauge = gauge.with_suffix(".csv.gz")
    coastal = pd.read_csv(gauge)
    pressure = pd.read_csv(folder / "dart_52405.csv")
    # Station order follows the response matrices. Use minutes and metres.
    limits = [(21, 110), (23, 50), (47, 110), (47, 110), (85, 110), (95, 150)]
    noise = [0.00993, 0.01454, 0.00750, 0.02466, 0.0009, 0.00391]
    floor = [0.12, 0.055, 0.045, 0.05, 0.002, 0.008]
    clock = pd.DataFrame(dict(minute=np.round(np.arange(-180, 150) + 0.3, 2)))
    rows = []
    for j, name in enumerate(TG):
        lo, hi = limits[j]
        if name == "DART":
            p = pressure[pressure.minutes.between(lo, hi) & (pressure.bridged == "no")]
            # The fit uses 10 micrometre increments. Explicit decimal ties preserve
            # the last digit when reading the more finely tabulated centimetres.
            y = np.array(
                [
                    float(Decimal(str(v)).quantize(Decimal(".001"), rounding=ROUND_HALF_UP)) / 100
                    for v in p.detided_cm
                ]
            )
        else:
            obs = coastal[coastal.station == name]
            values = obs.set_index("minutes").detided_m.reindex(clock.minute)
            clock[name] = values.notna().to_numpy(int)
            p = obs[obs.minutes.between(lo, hi) & (obs.status == "measured")]
            y = p.detided_m.values
        t = p.minutes.values
        scale = np.full(len(t), np.hypot(noise[j], floor[j]))
        if name == "Talengen":
            scale[t < 27] = np.hypot(scale[t < 27], 0.09)
        step = clock_matrix(name)[1] @ np.ones(150)
        rows.append(
            pd.DataFrame(
                dict(
                    station=name,
                    station_index=j,
                    minute=t,
                    level_m=y,
                    scale_m=scale,
                    filtered_step=step[np.floor(t).astype(int)],
                )
            )
        )
    waves = pd.concat(rows, ignore_index=True)
    pd.testing.assert_frame_equal(clock, read("clock"))
    pd.testing.assert_frame_equal(waves, read("waves"), atol=1.0e-13, rtol=1.0e-12)
    save("clock", clock)
    save("waves", waves)
    print(len(waves), "sea-level samples and", len(clock), "clock rows agree")


def check():
    observations()
    units = pd.read_csv(UNITS / "units.csv", comment="#")
    pd.testing.assert_frame_equal(units, read("gaussians"), check_dtype=False)
    with np.load(UNITS / "reciprocal.npz") as data:
        np.testing.assert_array_equal(data["unit_id"], units.id)
        np.testing.assert_array_equal(data["gauge_id"][:6], np.arange(1, 7))
        np.testing.assert_array_equal(data["time_s"], SNAP_TIME)
        rec = windows(data["eta_m"][:, :6].transpose(2, 1, 0))
    ref = np.load(GREENS / "water.npz")["response"]
    np.testing.assert_allclose(rec, ref, atol=1e-12)
    print("Maximum error in filtered reciprocal Gaussian responses", abs(rec - ref).max())
    with np.load(GREENS / "reciprocal.npz") as beds:
        for key in ("double", "bend", "long"):
            wave = windows(beds[key])
            ref = np.load(GREENS / (key + ".npz"))["direct_wave"]
            np.testing.assert_allclose(wave, ref, atol=1e-12)
            print(key, "maximum error in filtered patch responses", abs(wave - ref).max())
    with np.load(UNITS / "units_5s.npz") as raw:
        np.testing.assert_array_equal(raw["unit_id"], units.id)
        np.testing.assert_array_equal(raw["gauge_id"][:6], np.arange(1, 7))
        for col in ("lon", "lat", "radius_km"):
            np.testing.assert_allclose(raw["unit_" + col], units[col], atol=1.0e-7)
        direct = windows(raw["eta"][:, :6].transpose(2, 1, 0), raw["time"])
    rows = []
    obs = read("waves")
    for st in TG:
        k = obs.station == st
        err = np.linalg.norm(direct[k] - rec[k]) / np.linalg.norm(direct[k])
        corr = np.corrcoef(direct[k].ravel(), rec[k].ravel())[0, 1]
        rows.append(dict(station=st, relative_rms=err, correlation=corr))
    print(pd.DataFrame(rows).to_string(index=False))
    save("direct_comparison", rows)
    # Same penalties and receiver gain, changing only the propagation operator.
    from fit_surface import estimate

    alternative, _ = estimate(response=direct)
    base, _ = estimate(response=rec)
    save(
        "direct_surface",
        base.rename(columns={"amplitude_m": "reciprocal_m"}).assign(
            direct_m=alternative.amplitude_m
        ),
    )
    print(
        "Maximum coefficient shift using direct 5 s records (m)",
        abs(alternative.amplitude_m - base.amplitude_m).max(),
    )


if __name__ == "__main__":
    check()
