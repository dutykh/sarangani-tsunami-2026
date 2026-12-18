# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Sarangani. Estimate slip on a supplied mesh using the measured displacements and waveforms."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial.distance import cdist
from mechanics import Cone, fitted, regular, solve, xy, scan_gain

from records import DATA, GREENS, RESULTS, read, load_csv, write

LAND = ("pair", "layered")
TG = ("Talengen", "Davao", "Bitung", "Kema", "DART", "Malakal")


def land_design():
    """Rebuild each scene covariance and its three nuisance columns. All units are metres."""
    radar, gnss, noise = read("radar"), read("gnss"), read("covariance").set_index("scene")
    y = np.r_[radar.obs, gnss.value_m]
    X = np.zeros((len(y), 6))
    W = np.zeros((len(y), len(y)))
    rows = {}
    for i, name in enumerate(["sb6", "sb7"]):
        a = radar[radar.scene == name]
        j = rows[name] = a.index.to_numpy()
        p = np.column_stack(xy(a.lon, a.lat))
        cov = noise.loc[name]
        C = (
            cov.nugget_mm**2 * np.eye(len(j))
            + cov.correlated_mm**2 * np.exp(-cdist(p, p) / cov.decay_km)
        ) * 1.0e-6
        W[np.ix_(j, j)] = solve_triangular(cholesky(C, lower=True), np.eye(len(j)), lower=True)
        X[j, 3 * i : 3 * i + 3] = np.c_[np.ones(len(j)), a.lon - 125.25, a.lat - 6.0]
    rows["GNSS"] = np.arange(len(radar), len(y))
    W[len(radar) :, len(radar) :] = np.diag(1.0 / gnss.scale_m.values)
    return y, X, W, rows


def wave_design(operators, gain):
    """The Green records are already on the observed clocks and include the DART delay."""
    obs = read("waves")
    if "direct_wave" in operators:
        H = operators["direct_wave"].copy()
    else:
        H = np.load(GREENS / "water.npz", allow_pickle=False)["response"] @ operators["projection"]
    H[obs.station == "Talengen"] *= gain
    # The motion of the tide gauge is distinct from the dynamic water surface.
    H -= obs.filtered_step.values[:, None] * operators["site_up"][obs.station_index.values]
    return obs, H


def invert(
    name,
    smooth=None,
    tsunami=None,
    regional=None,
    dart=None,
    gain=None,
    north=False,
    cap=None,
    omit=(),
    directory=DATA,
):
    default = read("settings").set_index("model").loc[name]
    p = load_csv(directory / (name + "_mesh.csv"))
    maps = np.load(
        (GREENS if directory == DATA else directory) / (name + ".npz"), allow_pickle=False
    )
    if smooth is None:
        smooth = default.smooth
    if tsunami is None:
        tsunami = default.tsunami
    if regional is None:
        regional = default.regional
    if dart is None:
        dart = default.dart
    if cap is None:
        cap = default.ceiling
    if name != "long" and regional:
        raise ValueError("Only the long plane has regional Green functions.")
    if name in LAND and tsunami:
        raise ValueError("Use double, bend or long for the tsunami.")
    profile = (
        gain is None and default.propagation == "final" and tsunami > 0 and "Talengen" not in omit
    )
    if gain is None:
        gain = 1.0
    if any(v < 0 for v in (smooth, tsunami, regional, dart, gain, cap)):
        raise ValueError("Weights must be nonnegative.")
    y, X, W, rows = land_design()
    B = maps["land"]
    Z = np.c_[B, y]
    nuisance = np.linalg.pinv(W @ X) @ W
    Y = W @ (Z - X @ (nuisance @ Z))
    terms = {}
    for station, j in rows.items():
        terms[station] = (Y[j].T @ Y[j], 1.0 if name in LAND else 1.0 / len(j))
    if name not in LAND:
        gauges, G = wave_design(maps, gain)
        Z = np.c_[G, gauges.level_m] / gauges.scale_m.values[:, None]
        for station in TG:
            k = gauges.station == station
            mult = tsunami * (dart**2 if station == "DART" else 1.0) / (5.0 + dart**2)
            terms[station] = (Z[k].T @ Z[k], mult / k.sum())
        coast = read("coast")
        V = np.c_[maps["coast"], coast.reported_m] / coast.scale_m.values[:, None]
        terms["coast"] = (V.T @ V, 0.20 / len(V))
        if name == "long":
            terms["regional"] = (maps["regional"], regional)
    if set(omit) - set(terms):
        raise ValueError("Unknown data set " + str(set(omit) - set(terms)))
    H = np.zeros((B.shape[1] + 1,) * 2)
    for key, (a, weight) in terms.items():
        if key not in omit:
            H += weight * a
    L, T = regular(p)
    R = (smooth**2 * L + T) / (1.0 if name in LAND else len(p))
    # Change only the Talengen rows when estimating a station amplitude.
    good = p.M500_per_m.values < 1.0e-11 if north else np.ones(len(p), bool)
    k = np.tile(good, 2)
    mu = p.M_per_m.values

    def solution(system):
        Q, b = system[:-1, :-1] + R, system[:-1, -1]
        x = np.zeros(len(b))
        if k.any():
            M = Q[np.ix_(k, k)]
            x[k] = solve(M, b[k])
            if cap:
                from mechanics import slip

                if mu @ slip(x) > cap:
                    x[k] = Cone(mu[good], cap).solve(M, b[k])
        return x

    if profile:
        hit = (gauges.station == "Talengen").values
        offset = wave_design(maps, 0.0)[1][hit]
        signal = G[hit] - offset
        scale = gauges.scale_m.values[hit, None]
        target = gauges.level_m.values[hit]
        original, factor = terms["Talengen"]
        base = H - original * factor

        def trial(value):
            Z = np.c_[offset + value * signal, target] / scale
            N = Z.T @ Z
            total = base + factor * N
            x = solution(total)
            a = np.r_[x, -1.0]
            return a @ total @ a + x @ R @ x, x, N

        gain = scan_gain(trial)[0]
        _, x, M = trial(gain)
        G[hit] = offset + gain * signal
        terms["Talengen"] = (M, factor)
    else:
        x = solution(H)
    est = fitted(p, x)
    est["M"] = mu * est.slip_m
    est["M500"] = est.M500_per_m * est.slip_m
    ramp = nuisance @ (y - B @ x)
    land = pd.DataFrame(
        dict(observed_m=y, elastic_m=B @ x, ramp_m=X @ ramp, residual_m=y - B @ x - X @ ramp)
    )
    out = dict(slip=est, land=land)
    if name not in LAND:
        out["waves"] = gauges.assign(predicted_m=G @ x, Talengen_gain=gain)
    a = np.r_[x, -1.0]
    out["errors"] = pd.DataFrame(
        [
            dict(
                group=s,
                used=s not in omit and factor > 0,
                squared_residual=a @ M @ a,
                weight=0 if s in omit else factor,
            )
            for s, (M, factor) in terms.items()
        ]
    )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=list(read("settings").model))
    for flag, hint in [
        ("smooth", "Laplacian multiplier"),
        ("tsunami", "waveform group weight"),
        ("regional", "regional group weight on long"),
        ("dart", "relative DART amplitude weight"),
        ("cap", "scalar moment limit in 1e20 N m, zero for free"),
    ]:
        parser.add_argument("--" + flag, type=float, help=hint)
    parser.add_argument(
        "--gain",
        type=float,
        help="fix the dynamic amplitude factor at Talengen instead of estimating it",
    )
    parser.add_argument(
        "--north", action="store_true", help="remove patches intersecting the area south of 5 N"
    )
    parser.add_argument("--omit", nargs="+", default=[], help="data sets to leave out")
    parser.add_argument("--output", type=Path)
    args = vars(parser.parse_args())
    name = args.pop("model")
    dest = args.pop("output") or RESULTS / (name + ("_north" if args["north"] else ""))
    out = invert(name, **args)
    dest.mkdir(exist_ok=True, parents=True)
    for k, v in out.items():
        write(dest / (k + ".csv"), v)
    if "waves" in out:
        print("Talengen amplitude factor", out["waves"].Talengen_gain.iloc[0])
    s = out["slip"]
    print("Moment in units of 1e20 N m", round(s.M.sum(), 5))
    if s.M.sum() > 0:
        print("South of 5 N, percent", round(100 * s.M500.sum() / s.M.sum(), 4))
    print(dest)


if __name__ == "__main__":
    main()
