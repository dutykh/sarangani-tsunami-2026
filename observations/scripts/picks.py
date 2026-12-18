# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Field picks. Brackets are visually selected from observed tide-residual excursions and quiet noise."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from records import RES, CLEAN, mad
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

# station: (first resolved onset bracket, first extremum search bracket, sign, strength, description)
WINDOWS = {
    "TBSSI": (
        21,
        24,
        22,
        27,
        -1,
        "B",
        "First resolved drawdown after the near-synchronous Indonesian precursor. Actual first tsunami polarity is uncertain. The local quadratic gives -0.112 m at 24.3 min.",
    ),
    "davo": (
        23,
        31,
        29,
        40,
        -1,
        "B",
        "First resolved drawdown. Earlier positive shoulder is comparable to quiet fluctuations.",
    ),
    "bitu": (
        47,
        55,
        54,
        62,
        1,
        "B",
        "Rise crosses a five-minute telemetry gap. Earlier weak extrema overlap background.",
    ),
    "KMMSI": (
        49,
        55,
        52,
        60,
        1,
        "C",
        "Candidate positive packet coherent with Bitung. Isolated earlier peaks also occur before the event.",
    ),
    "MRTMI": (
        73,
        80,
        76,
        84,
        1,
        "C",
        "First clearly recognizable oscillatory packet. Earlier signals near 59 min overlap noise; physical first polarity is open.",
    ),
    "mala": (
        101,
        106,
        104,
        111,
        1,
        "B",
        "The radars agree on the positive packet; a smaller crest near 94 min is marginal.",
    ),
    "kame": (
        96,
        103,
        99,
        108,
        1,
        "C",
        "Weak first positive packet, followed by a resolved trough.",
    ),
    "imek": (
        96,
        101,
        98,
        105,
        1,
        "C",
        "Possible positive packet; its size nearly equals the background upper tail.",
    ),
}


def baseline_ensemble(d):
    # Vary only the smooth subtidal component. All three estimates use the same samples and harmonic fit.
    primary = d.residual_m.to_numpy()
    diff = primary + d.tide_m.to_numpy() - d.harmonic_m.to_numpy()
    present = np.isfinite(diff)
    out = [primary]
    for width in (25, 55):
        weight = gaussian_filter1d(present.astype(float), width, mode="constant")
        sm = gaussian_filter1d(np.where(present, diff, 0.0), width, mode="constant") / np.maximum(
            weight, 1e-6
        )
        out.append(np.where(present & (weight > 0.32), diff - sm, np.nan))
    return np.array(out)


def main():
    inv = pd.read_csv(RES / "sensor_inventory.csv")
    cov = pd.read_csv(RES / "station_coverage.csv")
    out = []
    for row in inv.itertuples():
        c, sn = row.code, row.sensor
        key = c + "_" + sn
        corr = {"bitu_rad": -3.1, "mala_ra2": -0.9}.get(key, 0.0)
        p = CLEAN / (key + ".csv.gz")
        entry = dict(
            code=c,
            sensor=sn,
            provider=row.provider,
            native_dt_min=row.dt_min,
            feature_time_adjustment_min=corr,
            grade="U",
            interpretation="No attributable first motion resolved.",
        )
        if row.kind != "sea level":
            if row.kind.startswith("auxiliary"):
                entry["interpretation"] = "Auxiliary or unverified channel."
            elif c.startswith("dryu"):
                entry["interpretation"] = (
                    "IOC mirror of 21420. See the independent NDBC record and regional_pressure_bands.csv."
                )
            elif c.startswith("djve"):
                entry["interpretation"] = (
                    "Mirror of 56003. Fifteen-minute sampling cannot resolve the main tsunami band."
                )
            else:
                entry["interpretation"] = "IOC mirror of 52405. See the independent NDBC record."
        if not p.exists():
            if row.kind == "sea level":
                entry["interpretation"] = (
                    "Signal effectively constant, insufficient samples or cadence too coarse for the principal wave band."
                )
            out.append(entry)
            continue
        d = pd.read_csv(p)
        t = d.minute.to_numpy() + corr
        z = d.residual_m.to_numpy()
        ok = (
            d.raw_m.notna().to_numpy()
            & ~d.spike.to_numpy()
            & ~d.peer_outlier.to_numpy()
            & np.isfinite(z)
        )
        bg = (t >= -6 * 1440) & (t < 0) & ok
        est = baseline_ensemble(d)
        err = max(0.001, mad(z[bg])) if bg.sum() else np.nan
        entry.update(background_mad_m=err, sample_time_halfwidth_min=row.dt_min / 2)
        entry["measured_fraction_12h"] = ok[(t >= 0) & (t < 720)].sum() / 720
        w = WINDOWS.get(c)
        eligible = w and sn != "prs"
        if key == "mala_prs":
            entry["interpretation"] = "Large pressure offsets lack support from all three radars."
        if c == "pele":
            entry["interpretation"] = "No resolved tsunami above background in this record."
        if c == "pagb":
            entry["interpretation"] = (
                "Agency detection at this site; its centimetre-scale first phase is indistinct in the record."
            )
        if c == "abur":
            entry["interpretation"] = (
                "Agency reports 0.1 m. A late oscillatory train is visible, but onset and first sign overlap background."
            )
        if c == "SRMPI":
            entry["interpretation"] = (
                "Late energy enhancement; source attribution and first motion unresolved."
            )
        if c == "lega":
            entry["interpretation"] = (
                "A receiver fault in ra2 fails the co-located radar check."
                if sn == "ra2"
                else "Co-located primary radar shows centimetre-scale fluctuations."
            )
        if eligible:
            a, b, lo, hi, sgn, grade, note = w
            ids = np.flatnonzero((t >= lo) & (t <= hi) & ok)
            if len(ids):
                i = ids[np.argmax(sgn * z[ids])]
                entry.update(
                    grade=grade,
                    interpretation=note,
                    arrival_earliest_min=a,
                    arrival_latest_min=b,
                    first_polarity="positive" if sgn > 0 else "negative",
                    first_extremum_min=t[i],
                    first_extremum_m=z[i],
                    first_amplitude_unc_m=err,
                    arrival_convention="first distinguishable packet"
                    if grade == "C"
                    else "first resolved lobe",
                )
        if "first_polarity" in entry:
            entry["resolved_lobe_polarity"] = entry["first_polarity"]
            entry["first_amplitude_unc_m"] = max(err, np.nanmax(abs(est[:, i] - z[i])))
            if c == "TBSSI" or entry["grade"] == "C":
                entry["first_polarity"] = "uncertain"
        if c in ("davo", "TBSSI") and "first_extremum_m" in entry:
            native_min = d.minute.to_numpy()
            raw = d.raw_m.to_numpy()
            base = (native_min >= -90) & (native_min <= 12) & ok
            if base.sum() >= 72:
                coef = np.polyfit(native_min[base], raw[base], 2)
                local = raw[i] - np.polyval(coef, native_min[i])
                entry["first_quadratic_m"] = local
                entry["first_amplitude_unc_m"] = max(entry["first_amplitude_unc_m"], abs(local - z[i]))
        for hours in [6, 12]:
            ids = np.flatnonzero((t >= 0) & (t < hours * 60) & ok)
            if len(ids):
                for name, op in [
                    ("crest", np.argmax),
                    ("trough", np.argmin),
                    ("largest_abs", lambda v: np.argmax(np.abs(v))),
                ]:
                    i = ids[op(z[ids])]
                    entry[f"{name}_{hours}h_m"] = z[i]
                    entry[f"{name}_{hours}h_min"] = t[i]
                    altamp = []
                    alttime = []
                    for alternative in est:
                        valid = ids[np.isfinite(alternative[ids])]
                        if len(valid):
                            ix = valid[op(alternative[valid])]
                            altamp.append(alternative[ix])
                            alttime.append(t[ix])
                    half = row.dt_min / 2
                    entry[f"{name}_{hours}h_m_low"] = min(altamp) - err
                    entry[f"{name}_{hours}h_m_high"] = max(altamp) + err
                    entry[f"{name}_{hours}h_time_low_min"] = min(alttime) - half
                    entry[f"{name}_{hours}h_time_high_min"] = max(alttime) + half
        out.append(entry)
    for row in cov.itertuples():
        if not row.n_rows:
            out.append(
                dict(
                    code=row.code,
                    provider="IOC",
                    grade="U",
                    interpretation="Empty IOC response in the queried event window.",
                )
            )
    dart = pd.read_csv(RES / "dart_cleaned.csv")
    d = dart[(dart.minute > 86) & (dart.minute < 255)]
    z = d.local140_6_raw_cm / 100
    v = pd.read_csv(RES / "dart_sensitivity.csv")
    v = v[v.tide != "harmonic"]
    peak = v.crest_cm.median() / 100
    r = dict(
        code="52405",
        sensor="NDBC_T2",
        provider="NOAA NDBC",
        native_dt_min=1.0,
        feature_time_adjustment_min=0.0,
        grade="B",
        arrival_earliest_min=85,
        arrival_latest_min=89,
        first_polarity="positive",
        first_extremum_min=91.3,
        first_extremum_m=peak,
        first_amplitude_unc_m=0.0015,
        background_mad_m=0.0007,
        sample_time_halfwidth_min=0.5,
        arrival_convention="first resolved long-wave lobe; aftershock overlaps earlier times",
        interpretation="Largest measured long wave in the one-minute burst after the aftershock; high-rate coverage ends at +261.3 min.",
    )
    for name, i in [
        ("crest", z.idxmax()),
        ("trough", z.idxmin()),
        ("largest_abs", z.abs().idxmax()),
    ]:
        r["burst_" + name + "_m"] = z[i]
        r["burst_" + name + "_min"] = d.minute[i]
    out.append(r)
    path = RES / "regional_pressure_bands.csv"
    if path.exists():
        bands = pd.read_csv(path)
        sel = bands[(bands.station == 21420) & (bands.short_min == 8)].iloc[0]
        allbands = bands[bands.station == 21420]
        out.append(
            dict(
                code="21420",
                sensor="NDBC_T2",
                provider="NOAA NDBC",
                native_dt_min=1.0,
                feature_time_adjustment_min=0.0,
                grade="C",
                arrival_earliest_min=195,
                arrival_latest_min=205,
                first_polarity="uncertain",
                resolved_lobe_polarity="positive",
                first_extremum_min=sel.first_distinguishable_crest_min,
                first_extremum_m=sel.first_distinguishable_crest_m,
                first_amplitude_unc_m=max(
                    sel.quiet_peak_m, allbands.first_distinguishable_crest_m.std()
                ),
                background_mad_m=sel.quiet_sd_m,
                sample_time_halfwidth_min=0.5,
                burst_crest_m=sel.crest_m,
                burst_crest_min=sel.crest_min,
                burst_trough_m=sel.trough_m,
                burst_trough_min=sel.trough_min,
                burst_largest_abs_m=sel.crest_m,
                burst_largest_abs_min=sel.crest_min,
                interpretation="Candidate millimetric oscillatory packet on NDBC 21420 near Japan. First physical sign uncertain. Largest values from +175 to +248 min in the 8–28 min band.",
            )
        )
    pd.DataFrame(out).to_csv(RES / "picks.csv", index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
