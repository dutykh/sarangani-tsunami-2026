# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Compare the four extended-plane models under the two moment conventions."""
import numpy as np

from files import DATA, MODELS, records, report

MODELS_ON_PLANE = {
    "R1": ("model_R1_regional_only.csv", "slip_m"),
    "R2": ("abic_R2_long.csv", "slip_nnls_m"),
    "P + land": ("model_tele_geodetic_no_regional.csv", "slip_m"),
    "All data": ("model_all_data.csv", "slip_m"),
}


def rigidity_integrals(faults):
    """Integrate rigidity over each patch and its part south of 5° N, in N per patch."""
    def col(key):
        return np.array([float(s[key]) for s in faults])

    length, width = col("length_km"), col("width_km")
    z, lat = col("depth_sl_km"), col("lat")
    strike, dip = np.deg2rad(col("strike")), np.deg2rad(col("dip"))
    area = length * width * 1e6
    # Linearised meridional distance in km per degree at 5.6° N on WGS84.
    e2 = 6.6943799901413165e-3
    w = np.sqrt(1 - e2 * np.sin(np.deg2rad(5.6))**2)
    dy = np.pi/180 * 6378.137 * (1-e2) / w**3
    y = (5. - lat) * dy
    a = abs(length * np.cos(strike))
    b = -width * np.cos(dip) * np.sin(strike)
    span = width * np.sin(dip)
    # The latitude cut crosses a rectangular patch along a straight line.
    # Split each depth interval at both possible corners. The fraction of
    # the along-strike segment to the south is linear on every piece.
    total = np.zeros_like(z)
    south = np.zeros_like(z)
    for layer in records(DATA / "land" / "rigidity.csv"):
        shear = float(layer["GPa"]) * 1e9
        lo, hi = (np.clip((float(layer[k])-z)/span, -.5, .5) for k in ("top_km", "bottom_km"))
        t = np.sort([lo, hi, np.clip((y-a/2)/b, lo, hi), np.clip((y+a/2)/b, lo, hi)], axis=0)
        fraction = np.clip(.5 + (y-b*(t[:-1]+t[1:])/2)/a, 0, 1)
        total += shear * (hi-lo)
        south += shear * np.sum(fraction*np.diff(t, axis=0), axis=0)
    mu = np.where(z > 24., 72e9, 40e9)
    return area*mu, area*mu*(lat < 5.), area*total, area*south


def comparison():
    faults = records(MODELS / "subfaults_long_plane.csv")
    weights = rigidity_integrals(faults)
    for name, (file, key) in MODELS_ON_PLANE.items():
        slip = np.array([float(r[key]) for r in records(MODELS / file)])
        moment, south, layered, partial = (v @ slip for v in weights)
        yield name, moment/1e20, 2/3*(np.log10(moment)-9.1), 100*south/moment, layered/1e20, 100*partial/layered


if __name__ == "__main__":
    lines = ["Extended-plane models from subfault slips to the nearest millimetre",
             "Moments in units of 10^20 N m, southern shares in percent",
             "Model          Two layers and centres           Integrated layers and areas",
             "                 M0       Mw     South                 M0     South"]
    for name, m0, mw, south, lm, ls in comparison():
        lines.append(f"{name:12} {m0:7.3f}   {mw:6.2f}    {south:6.2f}             {lm:7.2f}    {ls:6.1f}")
    report("models", lines)
