# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Signed extrema in centimetres. Onsets and extrema refer to minutes after the earthquake."""

from decimal import Decimal as D
from readings import rows, publish

STATIONS = {
    ("davo", "ra2"): "Davao",
    ("TBSSI", "rad"): "Talengen*",
    ("bitu", "ras"): "Bitung",
    ("KMMSI", "rad"): "Kema*",
    ("MRTMI", "rad"): "Bere-Bere*",
    ("mala", "ra3"): "Malakal",
    ("kame", "rad"): "Kamesang*",
    ("imek", "rad"): "Imekang*",
    ("52405", "NDBC_T2"): "DART 52405",
    ("21420", "NDBC_T2"): "DART 21420*",
}


def pressure(code):
    if code == "52405":
        ensemble = [r for r in rows("results/dart_sensitivity.csv") if r["tide"] != "harmonic"]
        heights = [D(r["crest_cm"]) for r in ensemble]
    else:
        ensemble = [r for r in rows("results/regional_pressure_bands.csv") if r["station"] == code]
        heights = [100 * D(r["crest_m"]) for r in ensemble]
    times = [D(r["crest_min"]) for r in ensemble]
    interval = f"{min(times):.1f}" if min(times) == max(times) else f"{min(times):.0f}–{max(times):.0f}"
    return f"{min(heights):+.3f} to {max(heights):+.3f}", interval


def main():
    picks = {(r["code"], r["sensor"]): r for r in rows("results/picks.csv")}
    distances = {r["code"]: D(r["distance_km"]) for r in rows("results/stations.csv")}
    distances["21420"] = distances["dryu"]
    distances["52405"] = D(rows("data/dart_path.csv")[0]["path_km"])
    table = [
        ["Station", "km", "Onset (min)", "First lobe (cm)", "Time (min)", "Largest (cm)", "Time (min)"]
    ]
    for (code, sensor), station in STATIONS.items():
        r = picks[code, sensor]
        places = 3 if sensor == "NDBC_T2" else 1
        onset = "–".join(f"{D(r[k]):.0f}" for k in ["arrival_earliest_min", "arrival_latest_min"])
        first = f"{100 * D(r['first_extremum_m']):+.{places}f} ± {100 * D(r['first_amplitude_unc_m']):.{places}f}"
        if sensor == "NDBC_T2":
            peak, t = pressure(code)
        else:
            peak, t = f"{100 * D(r['largest_abs_6h_m']):+.1f}", f"{D(r['largest_abs_6h_min']):.1f}"
        table.append(
            [
                station,
                f"{distances[code]:.0f}",
                onset,
                first,
                f"{D(r['first_extremum_min']):.1f}",
                peak,
                t,
            ]
        )
    publish("observations", table)


if __name__ == "__main__":
    main()
