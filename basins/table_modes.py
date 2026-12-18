# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Numerical values behind the basin modes and the group-speed and delay curves."""

from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "results"


def read(name):
    return pd.read_csv(DATA / (name + ".csv"))


def main():
    out = []

    def add(frame):
        out.append(frame.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    modes = read("davao_modes")
    base = modes[modes.case == "SD05_15"]
    out.append("Davao Gulf, five longest periods")
    cols = ["case", "order", "period_min", "gauge_relative", "local_rms", "eigen_residual"]
    add(base.iloc[:5][cols[:-1]])
    # Follow the near-28-minute oscillation with the strongest local response.
    band = modes[(modes.case != "GEBCO_15") & modes.period_min.between(27, 29)]
    out.append("Davao Gulf, largest local RMS in the 27 to 29 minute band on the nested grids")
    add(band.loc[band.groupby("case", sort=False).local_rms.idxmax(), cols[:-1]])
    out.append("Davao Gulf, absolute maximum of the third mode for two depth thresholds")
    with np.load(DATA / "davao_shapes.npz") as f:
        x, y, wet, h, z = f["lon"], f["lat"], f["wet"], f["depth_m"], abs(f["phi"][2])
        for threshold in [0, 10]:
            j, i = np.unravel_index(np.argmax(np.where(wet & (h > threshold), z, -1)), h.shape)
            dlat, dlon = np.deg2rad([y[j] - 7.1537, x[i] - 125.6629])
            v = (
                np.sin(dlat / 2) ** 2
                + np.cos(np.deg2rad(y[j])) * np.cos(np.deg2rad(7.1537)) * np.sin(dlon / 2) ** 2
            )
            km = 12742 * np.arcsin(np.sqrt(v))
            out.append(
                f"Depth > {threshold} m, relative height {z[j, i]:.4f}, depth {h[j, i]:.3f} m, {x[i]:.4f}° E, {y[j]:.4f}° N, {km:.3f} km from gauge"
            )
    out.append("Buchwald rectangular ridge, minima of group speed")
    f = read("buchwald_rectangular")
    add(f[f.mesh_m == 0][["mode", "period_min", "group_m_s", "wavelength_km"]])
    out.append("Sangihe ridge, fundamental mode with 0.025° station spacing and 250 m transverse mesh")
    f = read("ridge_airy_path_delays")
    q = f[
        (f["mode"] == 1) & (f.dlat == 0.025) & (f.mesh_km == 0.25) & f.source_lat.isin([5.4, 5.2, 4.8])
    ]
    add(
        q.pivot_table(index=["bathymetry", "source_lat"], columns="period_min", values="arrival_min")[
            [14.0, 11.4]
        ]
        .reset_index()
        .rename(columns={14.0: "arrival_14min_min", 11.4: "arrival_11.4min_min"})
    )
    f = read("ridge_airy_band_slopes")
    q = f[(f["mode"] == 1) & (f.quantity == "arrival_min")]
    out.append(
        f"Arrival slopes over 11.4 to 14 min, {q.valid_intervals.sum()} intervals, minimum {q.minimum_slope.min():.6f}, maximum {q.maximum_slope.max():.6f} min per min"
    )
    f = read("ridge_airy_parameterization_check")
    out.append(
        f"Maximum absolute difference of group speeds at 14 min over {len(f)} modes, {abs(f.group_fixed_frequency - f.group_fixed_wavenumber).max():.4g} m/s"
    )
    out.append("Talengen response to each one-metre initial hump")
    add(
        read("hump_talengen")[
            [
                "source",
                "crossing_min",
                "first_crest_min",
                "first_crest_m",
                "highest_crest_1h_min",
                "highest_crest_1h_m",
                "model_94min_m",
                "model_100min_m",
            ]
        ]
    )
    text = "\n".join(out) + "\n"
    (DATA / "table_modes.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
