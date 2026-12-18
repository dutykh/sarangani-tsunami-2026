# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Signed initial sea surface from the 186 supplied Gaussian responses."""

import argparse
import numpy as np
from invert import TG
from records import ROOT, GREENS, read, write
from mechanics import xy


def design():
    c = read("gaussians")
    i = np.rint((c.lon - 124.5) / 0.1084).astype(int)
    j = np.rint((c.lat - 4.4) / 0.10792).astype(int)
    neighbours = {k: t for t, k in enumerate(zip(i, j))}
    L = -4.0 * np.eye(len(c))
    for t, (a, b) in enumerate(zip(i, j)):
        for k in [(a + 1, b), (a - 1, b), (a, b - 1), (a, b + 1)]:
            if k in neighbours:
                L[t, neighbours[k]] = 1.0
    x, y = xy(c.lon, c.lat)
    x0, y0 = xy(125.056, 5.5994)
    r = np.hypot(x - x0, y - y0)
    D = np.diag(r / r.max())
    return c, L, D


def estimate(alpha=None, beta=None, dart=None, gain=None, omit=(), response=None):
    c, L, D = design()
    values = read("water_settings").iloc[0]
    if alpha is None:
        alpha = values.alpha
    if beta is None:
        beta = values.beta
    if dart is None:
        dart = values.dart
    if gain is None:
        gain = values.gain
    if min(alpha, beta, dart, gain) < 0:
        raise ValueError("Weights must be nonnegative.")
    obs = read("waves")
    G = (
        np.load(GREENS / "water.npz", allow_pickle=False)["response"]
        if response is None
        else response.copy()
    )
    G[obs.station == "Talengen"] *= gain
    if set(omit) - set(TG):
        raise ValueError("Use a station name from waves.csv.")
    a = [alpha * L / np.sqrt(len(c)), beta * D / np.sqrt(len(c))]
    b = [np.zeros(2 * len(c))]
    for st in TG:
        if st in omit:
            continue
        k = (obs.station == st).values
        factor = (dart if st == "DART" else 1.0) / (np.sqrt(k.sum()) * obs.scale_m.values[k])
        a.append(G[k] * factor[:, None])
        b.append(obs.level_m.values[k] * factor)
    z = np.linalg.lstsq(np.vstack(a), np.concatenate(b), rcond=None)[0]
    return c.assign(amplitude_m=z), obs.assign(predicted_m=G @ z)


def sea_level(lon, lat, coefficients):
    """Evaluate in metres at any congruent arrays of longitude E and latitude N in degrees."""
    result = 0.0
    for r in coefficients.itertuples():
        a = (np.asarray(lon) - r.lon) * 111.195 * np.cos(np.deg2rad(r.lat))
        b = (np.asarray(lat) - r.lat) * 111.195
        result += r.amplitude_m * np.exp(-(a * a + b * b) / r.radius_km**2)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for var in ["alpha", "beta", "dart"]:
        p.add_argument("--" + var, type=float)
    p.add_argument("--gain", type=float)
    p.add_argument("--omit", nargs="+", default=[])
    c, obs = estimate(**vars(p.parse_args()))
    dest = ROOT / "results" / "surface"
    dest.mkdir(parents=True, exist_ok=True)
    write(dest / "gaussians.csv", c)
    write(dest / "waves.csv", obs)
    print(dest)
