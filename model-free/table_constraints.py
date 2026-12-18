# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Compact numerical summaries for the point-source, spectral and aftershock tests."""

from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent / "results"


def read(name):
    return pd.read_csv(DATA / (name + ".csv"))


def main():
    out = []

    def add(title, frame):
        out.extend([title, frame.to_string(index=False, float_format=lambda x: f"{x:.6f}")])

    add(
        "Point-source optima",
        read("point_fit")[
            ["selection", "n", "lat", "lon", "mean_excess_min", "n_in_2", "near_area_km2"]
        ],
    )
    reciprocal = read("station_reciprocity")
    for group in [reciprocal, reciprocal[reciprocal.both_in_fit]]:
        r = group.loc[group.absolute_difference_s.idxmax()]
        out.append(
            f"Maximum over {len(group)} station pairs, {r.station_a} to {r.station_b}, {r.absolute_difference_s} s"
        )
    times = read("all_source_station_times")
    pairs = times[~times.source.str.contains("_p")].forward_minus_reverse_min.abs().dropna()
    out.append(
        f"Absolute differences in point-source times over {len(pairs)} pairs, median {pairs.median():.4f}, 90th percentile {pairs.quantile(0.9):.4f}, maximum {pairs.max():.4f} min"
    )
    add(
        "Talengen forward times at one tenth of maximum uplift",
        times[(times.station == "TBSSI") & times.source.str.endswith("_p10")][
            ["source", "forward_minutes"]
        ],
    )
    channels = (
        "TBSSI_rad bitu_ras davo_ra2 mala_ra3 KMMSI_rad imek_rad kame_rad MRTMI_rad pele_rad".split()
    )
    add(
        "Spectral ratios with a 240 min Hann window",
        read("enrichment").set_index("channel").loc[channels].reset_index(),
    )
    delays = read("dart_delay")
    add("Phase delay at DART 52405", delays[(delays.depth_m == 4000) & (delays.period_min == 14)])
    factor = 10 ** (1.5 * 0.3)
    out.append(
        f"Displacement multiplier at fixed geometry for a magnitude increase of 0.3, {factor:.6f}"
    )
    shifts = read("aftershock_displacements")
    add(
        "Peak offshore displacement",
        shifts[shifts.case == "west"][["event", "origin_utc", "mb", "wet_uplift_mm"]],
    )
    waves = read("aftershock_gauges")
    add(
        "Aftershock waves at the three gauges on SD01",
        waves[(waves.grid_arcsec == 45) & waves.gauge.isin(["davo", "TBSSI", "DART"])][
            ["event", "gauge", "depth_m", "offset_km", "peak_abs_mm", "peak_min"]
        ],
    )
    text = "\n".join(out) + "\n"
    (DATA / "table_constraints.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
