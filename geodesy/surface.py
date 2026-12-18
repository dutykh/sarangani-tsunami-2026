# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Select penalties, profile the gain, test two restrictions and recover checkerboards."""

import numpy as np
import pandas as pd
from profile_fit import Estimate, held
from records import get, save
import sea_inverse as si


def shifts(e, g):
    designs = {
        n: b["X"] * (g if n == "Talengen" else 1.0) * np.sqrt(e.wt[n] / len(b["X"]))
        for n, b in e.data.items()
    }
    c = get("surface_checkerboard")
    reference = get("surface_checkerboard_scores")
    rows = []
    detail = []
    groups = {
        "all": list(designs),
        "Talengen and Malakal": ["Talengen", "Malakal"],
        "remaining four": [s for s in designs if s not in ("Talengen", "Malakal")],
    }
    groups.update({"without " + s: [k for k in designs if k != s] for s in designs})
    P0 = np.eye(len(e.P)) * np.trace(e.P) / len(e.P)
    for group, stations in groups.items():
        G = sum(designs[n].T @ designs[n] for n in stations)
        for tag, P in [("original", e.P), ("uniform", P0)]:
            if tag == "uniform" and group != "all":
                continue
            R = np.linalg.solve(G + P, G)
            for k in (1, 2, 4):
                t = c[c.scale == k]
                assert list(t.id) == list(e.ids)
                shifts = []
                for a in range(k):
                    for b in range(k):
                        x = 0.20 * (1 - 2 * (((e.ij[:, 0] + a) // k + (e.ij[:, 1] + b) // k) % 2))
                        y = R @ x
                        if a == b == 0:
                            np.testing.assert_allclose(x, t.input_m, atol=1.0e-12)
                            if group == "all" and tag == "original":
                                np.testing.assert_allclose(y, t.noiseless_m, atol=1.0e-9)
                        z = dict(
                            group=group,
                            penalty=tag,
                            scale_km=k * 12,
                            offset_x_cells=a,
                            offset_y_cells=b,
                        )
                        for area, idx in [("north", t.lat >= 5), ("south", t.lat < 5)]:
                            v = np.corrcoef(x[idx], y[idx])[0, 1]
                            z[area] = v
                            if a == b == 0 and group == "all" and tag == "original":
                                r = reference[
                                    (reference.scale == k) & (reference.subset == area)
                                ].iloc[0]
                                assert abs(v - r.corr_exact) < 1.0e-9
                        shifts.append(z)
                        detail.append(z)
                s = pd.DataFrame(shifts)
                rows.append(
                    dict(
                        group=group,
                        penalty=tag,
                        scale_km=k * 12,
                        orig_north=s.north.iloc[0],
                        orig_south=s.south.iloc[0],
                        positions=len(s),
                        south_higher=(s.south > s.north).sum(),
                        mean_north=s.north.mean(),
                        mean_south=s.south.mean(),
                        diag_north=R.diagonal()[t.lat >= 5].mean(),
                        diag_south=R.diagonal()[t.lat < 5].mean(),
                        Talengen_gain=g,
                        DART_multiplier=e.b.dart,
                        mean_penalty_diagonal=np.trace(P) / len(P),
                    )
                )
    results = pd.DataFrame(rows)
    z = results.query("group=='all' and scale_km==48 and penalty=='original'").iloc[0]
    assert z.south_higher == 12 and z.positions == 16
    w = results.query("group=='Talengen and Malakal' and scale_km==48").iloc[0]
    np.testing.assert_allclose(
        [w.orig_north, w.orig_south], [0.301898434851, 0.653735669591], atol=1.0e-9
    )
    save("surface_reason", rows)
    save("surface_origins", detail)
    ref = get("surface_reason")
    np.testing.assert_allclose(results.south_higher, ref.south_higher)
    np.testing.assert_allclose(results.orig_south, ref.orig_south, atol=1.0e-8)
    print(
        "48 km checkerboard, placements with higher correlation in the south",
        z.south_higher,
        "of",
        z.positions,
    )


def main():
    e = Estimate("surface")
    _, _, _, cv, _ = si.optimise(e.data, e.ids)
    save("surface_cv", cv)
    ref = get("surface_cv")
    np.testing.assert_allclose(cv.cv, ref.cv, atol=1e-8)
    best = cv.iloc[0]
    np.testing.assert_allclose([best.alpha, best.beta, best.dart], [e.b.alpha, e.b.beta, e.b.dart])
    print(
        "Surface weights",
        best.alpha,
        best.beta,
        best.dart,
        "maximum CV difference",
        max(abs(cv.cv.values - ref.cv.values)),
    )
    fits = {
        "all": e.solve(),
        "unit_gain": e.solve(fixed=1.0),
        "equal_gauges": e.solve(weights={**e.wt, "DART": 1.0}),
    }
    for key in ("no_ridge_up", "no_south_up"):
        fits[key] = e.solve(restrict=key)
    ref = get("surface_amplitudes")
    q = ref[["id", "lon", "lat"]].copy()
    results = []
    for tag, (gain, x, _) in fits.items():
        row = si.sea_volume(e.ids, x)
        results.append(dict(model=tag, gain=gain, **row))
        q[tag] = x
        if tag in ref:
            print(tag, "maximum amplitude change (m)", max(abs(x - ref[tag])))
            np.testing.assert_allclose(x, ref[tag], atol=1.0e-6)
    f = pd.DataFrame(results).set_index("model")
    save("surface_volume", f.reset_index())
    cols = ["south_up_km3", "south_net_km3", "ridge_up_km3", "ridge_net_km3", "gain"]
    print(f[cols].to_string())
    np.testing.assert_allclose(
        f[cols], get("surface_volume").set_index("model").loc[f.index, cols], atol=1e-5
    )
    gain, x, _ = fits["all"]
    scaled = {**e.data, "Talengen": {**e.data["Talengen"], "X": e.data["Talengen"]["X"] * gain}}
    fields, scores = si.checkerboard(
        scaled, x, e.ids, e.ij, e.P, e.b.dart, np.random.default_rng(7040626)
    )
    save("surface_checkerboard", fields)
    save("surface_checkerboard_scores", scores)
    np.testing.assert_allclose(fields.median_m, get("surface_checkerboard").median_m, atol=1e-8)
    np.testing.assert_allclose(
        pd.DataFrame(scores).corr_trial, get("surface_checkerboard_scores").corr_trial, atol=1e-8
    )
    shifts(e, gain)
    for tag, suffix in [("no_ridge_up", "leakage"), ("no_south_up", "no_south_up")]:
        draws, gains = e.simulate(fits["all"], fits[tag], 100, 8832)
        v = si.sample_volumes(e.ids, draws)
        save("surface_" + suffix, v.assign(gain=gains))
        prior = get("surface_" + suffix)
        np.testing.assert_allclose(v, prior[v.columns], atol=1.0e-6)
        for col in cols[:4]:
            count = (v[col] >= f.loc["all", col]).sum()
            print(tag, col, count, "of 100")
    draws, _ = e.simulate(fits["all"], fits["all"], 250, 7042008)
    qq = np.quantile(draws, [0.025, 0.5, 0.975], axis=1).T
    q[["q025", "median_m", "q975"]] = qq
    save("surface_amplitudes", q)
    np.testing.assert_allclose(qq, ref[["q025", "median_m", "q975"]], atol=1.0e-6)
    held(e)


if __name__ == "__main__":
    main()
