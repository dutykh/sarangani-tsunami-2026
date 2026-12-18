# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Southern slip on extended faults, estimated gain, northern controls and null trials."""

import argparse
import numpy as np
import pandas as pd
from mechanics import CAP, Cone, scan_gain, slip, fitted, solve
from profile_fit import Estimate, held
from records import save, get
from validation import NAME, TYPES, INVERT
from land import rms


def quantities(e, x):
    s = slip(x)
    m = e.p.info["local"] @ s
    south = e.p.info["local_500"] @ s
    return m, south, south / m


def diagnostics(e, label, solution):
    gain, x, _ = solution
    m, south, frac = quantities(e, x)
    o = e.p.o
    diff = o.d - e.p.B @ x
    residual = diff - o.X @ (o.H @ diff)
    scores = {}
    for name, j in o.slices.items():
        scores[name + "_wrms_mm"] = 1e3 * np.sqrt(
            np.average(residual[j] ** 2, weights=o.sigma[j] ** -2)
        )
    waves = []
    for st in INVERT:
        z = e.station(gain) if st == NAME else e.Z[st]
        error = z[:, -1] - z[:, :-1] @ x
        raw = error * e.data[st]["sig"]
        scores[st + "_rms_mm"] = 1000 * rms(raw)
        scores[st + "_ms"] = rms(error) ** 2
        waves.append(raw)
    scores["tsunami_rms_mm_pooled"] = 1.0e3 * rms(np.concatenate(waves))
    scores["equal_gauge_rms"] = np.sqrt(np.mean([scores[n + "_ms"] for n in INVERT]))
    return dict(model=label, gain=gain, M=m, M500=south, frac500=frac, **scores)


def compare_draws(e, suffix, draws, gains, threshold, tol=1.0e-6):
    m, s, f = quantities(e, draws)
    ref = get(e.key + "_" + suffix)
    count = int(np.sum(f >= threshold))
    assert len(f) == len(ref) == 100
    save(e.key + "_" + suffix, dict(draw=np.arange(len(f)), M=m, M500=s, frac500=f, gain=gains))
    print(
        e.key,
        suffix,
        "observed percent",
        100 * threshold,
        "at least observed",
        count,
        "/ 100, maximum fraction change",
        max(abs(f - ref.frac500)),
    )
    np.testing.assert_allclose(f, ref.frac500, atol=tol)
    assert count == int(sum(ref.frac500 >= threshold))
    return count


def capped_null(e):
    fit = e.solve(cap=CAP)
    north = e.solve(cap=CAP, restrict=e.null)
    p = e.p
    m = p.info["local"]
    cone = Cone(m, CAP)

    def solver(q, b):
        x = solve(q, b)
        return cone.solve(q, b) if m @ slip(x) > CAP else x

    p.store(NAME, e.station(fit[0]))
    noise = p.resample(fit[1], 100, np.random.default_rng(8832))
    data = {**e.Z, NAME: e.station(north[0])}
    synth = {n: (v[:, :-1] @ north[1])[:, None] + noise[n] for n, v in data.items()}
    rhs = sum(e.wt[n] * v[:, :-1].T @ synth[n] / len(v) for n, v in data.items() if n != NAME)
    wt = e.wt[NAME] / len(e.static)
    h = rhs + wt * e.static.T @ synth[NAME]
    d = wt * e.dyn.T @ synth[NAME]
    K = e.rest[:-1, :-1] + e.P
    a = K + wt * e.static.T @ e.static
    b = wt * e.static.T @ e.dyn
    b += b.T.copy()
    D = wt * e.dyn.T @ e.dyn
    ys = []
    gs = []
    for i in range(100):

        def one(g):
            H = a + g * b + g**2 * D
            f = h[:, i] + g * d[:, i]
            x = solver(H, f)
            return x @ H @ x - 2 * x @ f, x

        g = scan_gain(one)[0]
        ys.append(one(g)[1])
        gs.append(g)
        if i % 20 == 19:
            print(e.key, "capped draw", i + 1, flush=True)

    draws = np.array(ys).T
    assert (m @ slip(draws)).max() < CAP + 0.00005
    compare_draws(e, "gcmt_free_null", draws, gs, quantities(e, fit[1])[2], tol=0.0001)


def study(e, quick=False):
    key = e.key
    p = e.p
    standard = e.solve()
    north = e.solve(restrict=e.null)
    assert quantities(e, north[1])[1] < 1.0e-9
    controls = {
        "joint": standard,
        "joint_north": north,
        "unit_gain": e.solve(fixed=1.0),
        "equal_gauges": e.solve(weights=p.weights(e.b.tsunami, e.b.regional, dart=1.0)),
        "omit_tsunami": e.solve(weights={k: t for k, t in e.wt.items() if k not in INVERT}),
        "gcmt": e.solve(cap=CAP),
        "gcmt_north": e.solve(cap=CAP, restrict=e.null),
    }
    scores = held(e)
    rows = []
    for tag, fit in controls.items():
        row = diagnostics(e, tag, fit)
        rows.append(row)
        ref = (
            get(key + ("_moment_test" if tag.startswith("gcmt") else "_models"))
            .set_index("model")
            .loc[tag]
        )
        np.testing.assert_allclose(
            [row["M"], row["frac500"], row["gain"]], [ref.M, ref.frac500, ref.gain], atol=0.0001
        )
        if tag in ("joint", "joint_north"):
            fname = key + ("_north" if tag == "joint_north" else "")
            x = fit[1]
            q = fitted(p.p, x)
            save(
                fname + "_slip",
                q.assign(M=p.info["local"] * q.slip_m, M500=p.info["local_500"] * q.slip_m),
            )
            np.testing.assert_allclose(q.slip_m, get(fname).slip_m, atol=1.0e-6)
            row["held_tsunami_score"] = scores.set_index("model").loc[tag, "sea_cv"]
            if fname in get("summary").source.values:
                target = get("summary").set_index("source").loc[fname]
                for col in [
                    "sb6_wrms_mm",
                    "GNSS_wrms_mm",
                    "tsunami_rms_mm_pooled",
                    "held_tsunami_score",
                ]:
                    np.testing.assert_allclose(row[col], target[col], atol=1.0e-6)
                np.testing.assert_allclose(
                    row["equal_gauge_rms"],
                    target.tsunami_rms_standardised_equal_gauges,
                    atol=1.0e-7,
                )
    print(
        key,
        pd.DataFrame(rows)[
            [
                "model",
                "gain",
                "M",
                "frac500",
                "sb6_wrms_mm",
                "GNSS_wrms_mm",
                "tsunami_rms_mm_pooled",
                "equal_gauge_rms",
            ]
        ].to_string(index=False),
    )
    # Fixed unit gain has its own residual sample, following 250 recovery draws.
    u = controls["unit_gain"][1]
    u0 = e.solve(restrict=e.null, fixed=1.0)[1]
    _, L = p.ensemble(u, u0, e.wt, e.P, 250, 100, np.random.default_rng(7042008))
    rows[2]["null_ge"] = compare_draws(e, "unit_null", L, np.ones(100), rows[2]["frac500"])
    Y, gains = e.simulate(standard, north, 100, 8832)
    rows[0]["null_ge"] = compare_draws(e, "leakage", Y, gains, rows[0]["frac500"])
    save(key + "_fits", rows)
    if not quick:
        draws, _ = e.simulate(standard, standard, 250, 7042008)
        q = np.quantile(slip(draws), [0.025, 0.5, 0.975], axis=1).T
        ref = get(key)[["q025", "median", "q975"]]
        np.testing.assert_allclose(q, ref, atol=2.0e-5)
        print(key, "maximum recovery quantile difference in m", abs(q - ref.values).max())
        save(key + "_recovery", pd.DataFrame(q, columns=["q025_m", "median_m", "q975_m"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=TYPES)
    parser.add_argument(
        "--capped-nulls", action="store_true", help="repeat the tests with the moment ceiling"
    )
    parser.add_argument("--quick", action="store_true", help="skip the 250 recovery simulations")
    args = parser.parse_args()
    for key in [args.model] if args.model else TYPES:
        e = Estimate(key)
        if args.capped_nulls:
            capped_null(e)
        else:
            study(e, args.quick)
