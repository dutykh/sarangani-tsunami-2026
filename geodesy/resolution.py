# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Block bootstrap, sensitivity and checkerboard recovery for the land data."""

import numpy as np
import pandas as pd
from mechanics import Cone, points, slip, dx, dy
from records import DATA, RESULTS, get, read, save as write
from land import Obs, project_precision, BEAMS, rms
from search import model


def centroid(p, prof):
    # Integrate both first and zeroth moments. Down-dip fractions run from -1/2 to +1/2.
    q = p[["lon", "lat", "depth_km"]].to_numpy()
    s, d = np.deg2rad(p.strike), np.deg2rad(p.dip)
    direction = (
        np.c_[np.cos(s) * np.cos(d) / dx, -np.sin(s) * np.cos(d) / dy, np.sin(d)]
        * p.width_km.values[:, None]
    )
    total = np.zeros(4)
    for a, b, g in prof[["top_km", "bottom_km", "GPa"]].to_numpy():
        lo, hi = [np.clip((v - q[:, 2]) / direction[:, 2], -0.5, 0.5) for v in (a, b)]
        mu = (p.area_km2 * p.slip_m).values * g * 1e-5 * (hi - lo)
        total += np.r_[mu.sum(), mu @ (q + direction * ((hi + lo) / 2)[:, None])]
    return total[0], total[1:] / total[0]


def quant(a):
    return np.quantile(a, [0.025, 0.5, 0.975], axis=0)


def summary(name, kind, p, info, X, G, obs):
    # X has one fit per column. Work in the two rake components before taking the magnitude.
    S = slip(X)
    pos = p[["lon", "lat", "depth_km"]].to_numpy()
    w = info["local"][:, None] * S
    m = w.sum(axis=0)
    lon, lat, z = pos.T @ (w / m)
    val = dict(
        model=name,
        replicate=np.arange(len(m)),
        method=kind,
        moment=m,
        moment33=info["33"] @ S,
        deep=w[p.sheet == "deep"].sum(axis=0),
        south556=info["local_556"] @ S,
        south500=info["local_500"] @ S,
        fraction500=(info["local_500"] @ S) / m,
        lon=lon,
        lat=lat,
        depth=z,
        peak_m=S.max(axis=0),
    )
    return pd.DataFrame(val)


def run():
    obs = Obs()
    P = project_precision(obs)
    rng = np.random.default_rng(20260607)
    title = []
    sitesout = []
    patches = []
    tests = []
    res = []
    draw = []
    for name in ["pair", "layered", "west", "east"]:
        p, G, x, M, info = model(name, obs)
        p = p.assign(rake0=p.rake)
        mass, center = centroid(p.assign(slip_m=slip(x)), read("rigidity"))
        print(
            "Centroid E, N, depth in km",
            center,
            "moment",
            mass,
            "deep share",
            (info["local"] * slip(x))[p.sheet == "deep"].sum() / mass,
        )
        np.testing.assert_allclose(
            center,
            get("centroids")
            .set_index("model")
            .loc["refitted" if name == "layered" else name, ["lon", "lat", "depth"]]
            .to_numpy(float),
            atol=1e-5,
        )

        print(name, flush=True)
        cap = Cone(info["local"])
        B = obs.project(G)
        W = B.T @ P
        Q = W @ B + M
        n = len(p)
        d0 = B @ x
        beta = obs.H @ (obs.d - d0)
        mean = d0 + obs.X @ beta
        e = obs.d - mean
        s = slip(x)
        # Test alternating one- and two-patch wavelengths under the same seismic-moment ceiling.
        if name in ("pair", "layered"):
            mid = (B[:, :n] + B[:, n:]) / np.sqrt(3)
            los = mid[: obs.m]
            projected = mid - obs.X @ (obs.H @ mid)
            Z = obs.W @ projected
            row = p.copy().assign(model=name, slip_m=s)
            for b, k in obs.slices.items():
                row[b + "_snr"] = np.linalg.norm(Z[k], axis=0)
                row[b + "_peak_mm"] = np.max(abs(mid[k]), axis=0) * 1000
            row["peak_los_mm"] = np.max(abs(los), axis=0) * 1000
            row["LOS_snr"] = np.linalg.norm(Z[: obs.m], axis=0)
            row["joint_snr"] = np.linalg.norm(Z, axis=0)
            row["LOS_snr_minus"] = np.linalg.norm(
                (obs.W @ (B - obs.X @ (obs.H @ B)))[: obs.m, :n], axis=0
            )
            row["LOS_snr_plus"] = np.linalg.norm(
                (obs.W @ (B - obs.X @ (obs.H @ B)))[: obs.m, n:], axis=0
            )
            row["fraction556"] = info["local_556"] / info["local"]
            row["fraction500"] = info["local_500"] / info["local"]
            res.append(row)
            for scale in [1, 2]:
                truth = ((p.i // scale + p.j // scale) % 2).to_numpy(float)
                truth *= 5.8 / (info["local"] @ truth)
                synthetic = mid @ truth + obs.X @ beta
                # Estimate offsets and slopes afresh for every realisation, including the noise-free case.
                d = synthetic[:, None] + obs.chol @ rng.normal(size=(obs.n, 80))
                f = W @ np.column_stack([synthetic, d])
                X = np.column_stack([cap.solve(Q, v) for v in f.T])
                vals = slip(X)
                lo, med, hi = quant(vals[:, 1:].T)
                patches.append(
                    p[["sheet", "patch", "lon", "lat", "depth_km", "i", "j"]].assign(
                        model=name,
                        scale=scale,
                        true_m=truth,
                        exact_fit_m=vals[:, 0],
                        q025=lo,
                        median_m=med,
                        q975=hi,
                    )
                )
                for group, sel in [
                    ("all", np.ones(n, bool)),
                    ("north", p.lat >= 5.56),
                    ("middle", (p.lat < 5.56) & (p.lat >= 5)),
                    ("south", p.lat < 5),
                    ("deep", p.sheet == "deep"),
                    ("shallow", p.sheet == "shallow"),
                ]:
                    values = vals[sel]
                    target = truth[sel]

                    def corr(s):
                        if np.std(s) < 1e-12 or np.std(target) < 1e-12:
                            return np.nan
                        return np.corrcoef(target, s)[0, 1]

                    corrs = np.array([corr(z) for z in values[:, 1:].T])
                    tests.append(
                        dict(
                            model=name,
                            scale=scale,
                            group=group,
                            n=len(target),
                            input_peak=truth.max(),
                            noiseless_corr=corr(values[:, 0]),
                            noiseless_rms_m=rms(values[:, 0] - target),
                            median_corr=corr(med[sel]),
                            median_trial_corr=np.nanmedian(corrs),
                            median_trial_rms=np.median(
                                np.sqrt(np.mean((values[:, 1:] - target[:, None]) ** 2, axis=0))
                            ),
                        )
                    )
        for method in ["cov", "blocks"] if name in ("pair", "layered") else ["blocks"]:
            nboot = 250 if name in ("pair", "layered") else 100
            noise = obs.chol @ rng.normal(size=(obs.n, nboot))
            if method == "blocks":
                # One independent random sign per scene and 18 km tile, random tiling origin. New station noise.
                for b in BEAMS:
                    k = obs.slices[b]
                    coords = points(obs.r.iloc[k])
                    for j in range(nboot):
                        ij = np.floor((coords + rng.uniform(0, 18, 2)) / 18).astype(int)
                        _, ids = np.unique(ij[:, 0] + ij[:, 1] * 100, return_inverse=True)
                        noise[k, j] = e[k] * rng.choice([-1.0, 1.0], size=ids.max() + 1)[ids]
            y = mean[:, None] + noise
            f = W @ y
            X = np.column_stack([cap.solve(Q, t) for t in f.T])
            draws = summary(name, method, p, info, X, G, obs)
            beta_all = obs.H @ (y - B @ X)
            for k in range(6):
                draws["ramp" + str(k)] = beta_all[k]
            draw.append(draws)
            if name == "pair" and method == "blocks":
                RESULTS.mkdir(exist_ok=True)
                np.savez_compressed(RESULTS / "ramp_draws.npz", beta=beta_all)
                np.testing.assert_allclose(
                    beta_all, np.load(DATA / "ramp_draws.npz")["beta"], atol=2e-5
                )
            for k in draws.columns[3:]:
                lo, med, hi = quant(draws[k])
                title.append(
                    dict(
                        model=name,
                        method=method,
                        quantity=k,
                        q025=lo,
                        median=med,
                        q975=hi,
                        sd=draws[k].std(),
                    )
                )
            lo, med, hi = quant(slip(X).T)
            arr = p[["sheet", "patch", "lon", "lat", "depth_km", "i", "j"]].assign(
                model=name, method=method, fit_m=s, q025=lo, median_m=med, q975=hi
            )
            write(name + "_slip_" + method, arr)
            U = G[obs.n :, 2] @ X
            lo, med, hi = quant(U.T)
            sitesout.append(
                obs.c.assign(
                    model=name,
                    method=method,
                    up_m=G[obs.n :, 2] @ x,
                    q025=lo,
                    median_m=med,
                    q975=hi,
                )
            )
            print(name, method, nboot, flush=True)
        write("bootstrap", title)
        write("bootstrap_sites", pd.concat(sitesout))
        write("bootstrap_draws", pd.concat(draw))
        write("resolution", pd.concat(res))
        write("checkerboard", pd.concat(patches))
        write("checkerboard_scores", tests)
    r = pd.concat(res)
    np.testing.assert_allclose(r.LOS_snr, get("resolution").LOS_snr, atol=1e-7)
    np.testing.assert_allclose(
        pd.DataFrame(tests).median_trial_corr,
        get("checkerboard_scores").median_trial_corr,
        atol=1e-4,
    )
    # Apply the central rake to each patch of the extended single plane in turn.
    from records import GREENS

    b = np.load(GREENS / "long.npz")["land"]
    mid = (b[:, :345] + b[:, 345:]) / np.sqrt(3)
    southern = read("long_mesh").lat.values < 5
    pgen = np.flatnonzero(obs.g.name == "PGEN") + obs.m
    print(
        "Peak mm per metre south of 5 N, radar and PGEN",
        1000 * abs(mid[: obs.m, southern]).max(),
        1000 * abs(mid[pgen][:, southern]).max(),
    )


if __name__ == "__main__":
    run()
