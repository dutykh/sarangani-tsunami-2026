# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Read the archived measurements and models, and write separate rerun tables."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
GREENS = DATA / "greens"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"


# The Python equations use short names. The CSV headings carry the corresponding units.
def headings(name):
    names = {
        "crop_south_up": "crop_south_up_km3",
        "vp": "vp_km_s",
        "vs": "vs_km_s",
        "rho": "rho_g_cm3",
        "obs": "obs_m",
        "velocity": "velocity_km_s",
        "speed": "speed_km_s",
        "M_per_m": "M_1e20_Nm_per_m",
        "M500_per_m": "M500_1e20_Nm_per_m",
        "moment_1e20": "moment_1e20_Nm",
        "centroid_depth": "centroid_depth_km",
    }
    for key in "strike dip rake rake0".split():
        names[key] = key + "_deg"
    for key in (
        "below50 below50_north deep_sheet below50_west "
        "M M500 M556 M33 scalar_33 scalar_KK peak_south_M moment_556 moment_500 "
        "tensor_norm EE EN EU NN NU UU local ceiling best minimum feasible_max outer_max "
        "total_min_case total_max_case requested achieved total target moment33 deep south556 south500"
    ).split():
        names[key] = key + "_1e20_Nm"
    for key in (
        "ridge_peak south_peak near_raw near_corr raw corrected pred vertical_if_pair_H "
        "pred_U_here horizontal_los ramp_abs_p975 noise U_lo_if_H20 U_hi_if_H20 "
        "min_U max_U required_tide_fit tide_lo tide_hi tolerance max_discrepancy "
        "Tucal Tagen Patuco Pangyan Balangonan fitted lower upper sigma_fixed "
        "input_peak median_trial_rms rms_exact rms_noisy obs_lo obs_hi pred_lo pred_hi residual_lo residual_hi"
    ).split():
        names[key] = key + "_m"
    if name != "bootstrap" and not name.endswith("_recovery"):
        names.update(q025="q025_m", q975="q975_m")
    if name in ("long", "double", "bend", "pair", "layered"):
        names["median"] = "median_m"
    if name == "surface_amplitudes":
        for key in ["all", "no_ridge_up", "no_south_up", "unit_gain", "equal_gauges"]:
            names[key] = key + "_m"
    if name.endswith(("_models", "_moment_test")) or name in ("bootstrap_draws", "centroids"):
        names["depth"] = "depth_km"
    if name in ("site_radar", "coastal_pixels"):
        names.update(radius="radius_km", mad="mad_m", residual="residual_m")
    if name == "west_anomaly":
        names["width"] = "width_km"
    if name == "unit_points":
        names.update(
            depth="depth_m",
            header_depth="header_depth_m",
            z_csv="z_csv_m",
            x_csv="x_csv_deg",
            y_csv="y_csv_deg",
        )
    if name == "uplift_bounds":
        names.update(fit="fit_m", reported="reported_m")
    if name == "regional_samples":
        names.update(scale="scale_m")
    if name in ("coastal_groups", "bootstrap_draws"):
        names.pop("moment_1e20")
        names["moment"] = "moment_1e20_Nm"
    if name in ("moment_bounds", "total_bounds"):
        names.update(cap="cap_1e20_Nm")
    if name == "bootstrap_draws":
        for i in range(6):
            key = "ramp" + str(i)
            names[key] = key + ("_m_deg" if i % 3 else "_m")
    return names


def load_csv(path):
    names = headings(path.stem)
    return pd.read_csv(path, comment="#").rename(columns={v: k for k, v in names.items()})


def read(name):
    return load_csv(DATA / (name + ".csv"))


def get(name):
    return load_csv(MODELS / (name + ".csv"))


def write(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.rename(columns=headings(path.stem)).to_csv(path, index=False, float_format="%.12g")


def save(name, rows):
    write(RESULTS / (name + ".csv"), pd.DataFrame(rows))


def print_table(name, rows):
    """Print the table and retain the same numbers as tab-separated text."""
    text = "".join("\t".join(row) + "\n" for row in rows)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / ("table_" + name + ".txt")).write_text(text, encoding="utf-8")
    print(text, end="")
