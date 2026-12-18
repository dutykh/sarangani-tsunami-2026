# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Recount the regional, teleseismic and joint tests of southern rupture."""
import numpy as np

from files import DATA, records, report
from table_models import comparison


def draws(name, test):
    rows = records(DATA / "null_tests" / f"{name}.csv")
    selected = [r for r in rows if r["test"] == test]
    assert [int(r["draw"]) for r in selected] == list(range(len(selected)))
    return {k: np.array([float(r[k]) for r in selected]) for k in selected[0] if k not in ("test", "draw")}


def interval(sample, spec=".2f"):
    lo, mid, hi = np.percentile(sample, [5, 50, 95])
    return f"{mid:{spec}} ({lo:{spec}} to {hi:{spec}})"


def tail(sample, threshold):
    exceed = np.count_nonzero(sample >= threshold)
    n = len(sample)
    p = exceed/n
    se = np.sqrt(p*(1-p)/n)
    return f"{exceed}/{n} = {p:.4f}, SE {se:.4f}" if exceed else f"0/{n}, resolution {1/n:.4f}"


def gain(row, key):
    return float(row[key+"extended_plane"]) - float(row[key+"ended_at_5N"])


def gain_summary(sample, key, observed):
    change = (sample[key+"extended_plane"] - sample[key+"ended_at_5N"])[1:]
    return f"observed {observed:+.4f}, null {interval(change, '+.4f')}, P {tail(change, observed)}"


def calibration(lines, observed):
    true = np.arange(0, 13, 3)
    cases = [draws("regional", "null")] + [
        draws(f"calibration_{percent:02}", "calibration") for percent in true[1:-1]
    ] + [draws("regional", "reverse")]
    lines += ["", "Calibration with 300 noisy draws at each true share",
              "True (%)   Recovered R1 (%)             Recovered R2 (%)"]
    for pct, data in zip(true, cases):
        lines.append(f"{pct:8}   {interval(data['R1_south_percent'][1:301]):28} "
                     f"{interval(data['R2_south_percent'][1:301])}")
    for key, value in observed.items():
        for limit, label in ((301, "300 each"), (None, "all 1000 at 0 and 12%")):
            lo, med, hi = np.array([np.percentile(d[key+"_south_percent"][1:limit], [5, 50, 95])
                                    for d in cases]).T
            assert all(np.all(np.diff(v) > 0) for v in (lo, med, hi))
            matched, lower, upper = [np.interp(value, v, true) for v in (med, hi, lo)]
            lines.append(f"{key}, {label}, linear interpolation gives median match {matched:.2f}%, "
                         f"central 90% range {lower:.2f} to {upper:.2f}% on the tested interval.")


def regional(lines):
    lags = records(DATA / "regional_lags.csv")
    obs = np.load(DATA / "regional" / "obs_regional.npz")
    fits = records(DATA / "regional_fits.csv")
    obs_share = {r["model"]: float(r["south_percent"]) for r in fits if r["n_subfaults"] == "345"
                 and r["windows"] == "4"}
    lines += ["Regional seismic waveforms and exact-operator null tests",
              f"The {len(lags)} stations span {obs['dist_km'].min():.0f} to {obs['dist_km'].max():.0f} km "
              f"and the passband spans {1/obs['fmax']:.0f} to {1/obs['fmin']:.0f} s.",
              "Fit                 Patches Windows    Mw      South (%)   Full VR   Thinned VR  Peak (m)"]
    for r in fits:
        lines.append(f"{r['model']:20} {r['n_subfaults']:>5}   {r['windows']:>4}    {float(r['Mw']):.4f}"
                     f"    {float(r['south_percent']):7.2f}    {float(r['vr_full']):.4f}"
                     f"     {float(r['vr_thin10']):.4f}      {float(r['max_slip_m']):4.1f}")
    reverse_moment = float(fits[2]["M0_Nm"])/.88
    lines += [f"The primary northern and 12% reverse truths have Mw {float(fits[2]['Mw']):.3f} "
              f"and {2/3*(np.log10(reverse_moment)-9.1):.3f}.",
              "The following intervals give the median and 5th to 95th percentiles of noisy draws.",
              "The probability P counts draws that reach or exceed the indicated fit.",
              "SE is the binomial standard error of that fraction."]
    for name, label in (("regional", "R1"), ("regional_r2truth", "R2")):
        sample, rev = draws(name, "null"), draws(name, "reverse")
        for model in ("R1", "R2", "R2_fixed"):
            key = model + "_south_percent"
            obs = obs_share[model[:2]]
            index = 0 if model == "R1" else 1
            score = "vr_full" if index == 0 else "vr_thin10"
            dv = float(fits[index][score]) - float(fits[index+2][score])
            lines += ["", f"{model} with {label} northern truth, observed {obs:.2f}%, "
                      f"noiseless null {sample[key][0]:.2f}%",
                      f"Null (%) {interval(sample[key][1:])}, P {tail(sample[key][1:], obs)}",
                      f"Reverse (%) {interval(rev[key][1:])}, P {tail(rev[key][1:], obs)}",
                      "VR gain, " + gain_summary(sample, model+"_VR_", dv)]
    calibration(lines, obs_share)
    lines += ["", "Regional prediction with a station left out, pooled VR"]
    cv = records(DATA / "loso_cv.csv")[-1]
    for model in ("r1", "r2fixed", "r2abic"):
        full, north = (float(cv[f"{model}_{plane}_heldout_vr"]) for plane in ("long", "short"))
        lines.append(f"{model:9}  extended {full:.4f}, north {north:.4f}, gain {full-north:+.4f}")
    for r in records(DATA / "late_moment.csv"):
        lines.append(f"{r['model']} last openings at {r['north_last_s']} s north and {r['south_last_s']} s "
                     f"south, {float(r['south_of_late_percent']):.0f}% of window moment at or after 50 s is southern.")
    lines.append(f"Refitting lags on each eight-window plane gives a gain of "
                 f"{float(fits[6]['vr_full'])-float(fits[5]['vr_full']):+.4f}.")


def tele(lines):
    baselines = {name: south for name, _, _, south, _, _ in comparison()}
    lines += ["", "Teleseismic late energy, time windows and moment bounds",
              "The P-only fits use no moment penalty. Joint fits use weight 0.3."]
    for r in records(DATA / "seismic_fits.csv"):
        name, obs = r["case"], float(r["south_percent"])
        sample, rev = draws(name, "null"), draws(name, "reverse")
        share = sample["south_percent"][1:]
        lines += ["", f"{name}, {r['stations']} stations, smoothing {r['smoothing']}, "
                  f"Mw {float(r['Mw']):.2f}, observed {obs:.2f}%",
                  f"Null (%) {interval(share)}, noiseless {sample['south_percent'][0]:.2f}%, "
                  f"P against this fit {tail(share, obs)}",
                  f"Reverse (%) {interval(rev['south_percent'][1:])}"]
        if r["baseline_correlation"] and name.endswith("4_windows"):
            base = baselines["All data" if name.startswith("all") else "P + land"]
            lines.append(f"Lagged baseline {base:.2f}%, slip correlation {float(r['baseline_correlation']):.3f}, "
                         f"P against baseline {tail(share, base)}")
        for key, label in (("VR_", "P"), ("VR_teleseismic_", "P"), ("VR_regional_", "Regional")):
            if key+"extended_plane" in sample:
                lines.append(f"{label} VR {float(r[key+'extended_plane']):.3f}, gain, "
                             + gain_summary(sample, key, gain(r, key)))
    r, = records(DATA / "lagged_null.csv")
    lines += ["", "Lagged P plus land, aggregate results reported in the paper",
              f"Null (%) {r['median_percent']} ({r['p05_percent']} to {r['p95_percent']}), "
              f"{r['reaching_threshold']}/{r['draws']} reaching {r['threshold_percent']}%, "
              f"unchanged with {r['correlation_check_km']} km radar correlation.",
              f"Positive held-out gains at {r['positive_cv']} of {r['stations']} stations.",
              "In-sample gains " + ", ".join(f"{s['station']} {float(s['gain']):+.2f}"
                                              for s in records(DATA / "lagged_gains.csv")),
              "The Global CMT reference is Mw 7.79 (6.11 × 10^20 N m)."]
    for r in records(DATA / "lagged_summary.csv"):
        lines.append(f"{r['fit']} Mw {r['Mw']}, {r['south_percent']}% south, "
                     f"P VR {r['VR_teleseismic']}, radar VR {r['VR_radar']}")
    lines.append("The PGEN fit was reported unchanged.")


if __name__ == "__main__":
    lines = []
    regional(lines)
    tele(lines)
    report("tests", lines)
