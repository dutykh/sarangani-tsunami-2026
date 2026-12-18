# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Independent site checks, joint feasibility of field heights and the western coast."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.optimize import brentq
from elastic import Mesh, field
from land import Obs, BEAMS, project_precision
from mechanics import xy, ref_lon, ref_lat, design, dx, dy, Cone, slip
from records import get, save as write, DATA
from search import model


def simultaneous():
    obs = Obs()
    P = project_precision(obs)
    rows = []
    for name in ["pair", "layered", "west", "east"]:
        p, G, x, M, info = model(name, obs)
        c = Cone(info["local"])
        B = obs.project(G)
        Q = B.T @ P @ B + M
        f = B.T @ P @ obs.d
        for group, idx in [
            ("islands", [9, 10, 11]),
            ("mainland", [5, 7]),
            ("together", [5, 7, 9, 10, 11]),
        ]:
            targets = obs.c.reported_m.to_numpy()[idx]
            H = G[obs.n + np.array(idx), 2]
            for tol in [0.001, 0.25, 0.50, 1.20]:
                E = np.vstack([H, -H])
                h = np.r_[targets, -targets] + tol
                rec = dict(model=name, group=group, tolerance=tol)
                try:
                    y = c.solve(Q, f, (E, h))
                except ValueError as e:
                    if "Infeasible" not in str(e):
                        raise
                    rows.append(dict(**rec, status=str(e)))
                    continue
                assert max(E @ y - h) < 2e-5
                diff = y - x
                rows.append(
                    dict(
                        **rec,
                        status="feasible",
                        delta_J=diff @ Q @ diff + 2 * diff @ (Q @ x - f),
                        max_discrepancy=max(abs(H @ y - targets)),
                        moment=info["local"] @ slip(y),
                        **{obs.c.site.iloc[i]: v for i, v in zip(idx, H @ y)},
                    )
                )
    write("coastal_groups", rows)

    ref = get("coastal_groups")
    np.testing.assert_allclose(pd.DataFrame(rows).delta_J, ref.delta_J, rtol=0.0001, atol=0.00001)
    print(
        pd.DataFrame(rows)
        .query("model=='pair' and group=='islands' and tolerance==.25")
        .to_string(index=False)
    )


def nearby():
    obs = Obs()
    stat = []
    pu = get("pair")
    mesh = Mesh("pair", pu.to_dict("records"))
    bootstrap = np.load(DATA / "ramp_draws.npz")["beta"]
    for jj, b in enumerate(BEAMS):
        a = np.load(DATA / (b + "_observed.npz"))
        sub = np.load(DATA / (b + "_coast.npz"))
        r = get("fit_ramps").query("model=='pair' & scene==@b")
        coeff = r[["intercept_m", "east_m_deg", "north_m_deg"]].values[0]
        z = a["toward_mm"]
        j, i = np.unravel_index(sub["index"], z.shape)
        x, y = a["lon"][i], a["lat"][j]
        z = z[j, i].astype(float) / 1000
        f = sub["coherence"]
        vec = sub["look"]
        grid = design(x, y)
        approach = z - grid @ coeff
        tree = cKDTree(np.column_stack(xy(x, y)))
        sig = obs.sigma[obs.slices[b][0]]
        for ii, o in obs.c.iterrows():
            centre = xy(o.lon, o.lat)
            idx = tree.query_ball_point(centre, 2.0)
            rec = dict(
                scene=b,
                idx=ii,
                site=o.site,
                kind=o.kind,
                lon=o.lon,
                lat=o.lat,
            )
            if idx:
                U = field(mesh, x[idx], y[idx], pu.slip_m.to_numpy())
                los = np.sum(U * vec[idx], axis=1)
            for radius in [0.5, 2.0]:
                for mincoh in [0.1, 0.2]:
                    rec0 = dict(rec, radius=radius, mincoh=mincoh, n=0)
                    if idx:
                        use = (
                            np.hypot(*xy(x[idx] - o.lon + ref_lon, y[idx] - o.lat + ref_lat))
                            <= radius
                        ) & (f[idx] >= mincoh)
                        if np.any(use):
                            ind = np.array(idx)[use]
                            v = vec[ind]
                            h = np.sum(v[:, :2] * U[use, :2], axis=1)
                            obs_up = (approach[ind] - h) / v[:, 2]
                            los_raw = z[ind]
                            amp = np.median(approach[ind])
                            mad = 1.4826 * np.median(abs(approach[ind] - amp))
                            # This is a conservative sensitivity envelope conditional on |horizontal motion| <= 0.20 m,
                            # not a claim about horizontal motion at the tip of the peninsula.
                            dr = np.median(grid[ind], axis=0) @ (
                                bootstrap[jj * 3 : jj * 3 + 3] - coeff[:, None]
                            )
                            bound = (
                                2 * sig
                                + np.percentile(abs(dr), 97.5)
                                + 0.2 * np.median(np.linalg.norm(v[:, :2], axis=1))
                            )
                            rec0.update(
                                n=len(ind),
                                lon_med=np.median(x[ind]),
                                lat_med=np.median(y[ind]),
                                raw=np.median(los_raw),
                                corrected=amp,
                                mad=mad,
                                pred=np.median(los[use]),
                                residual=np.median(approach[ind] - los[use]),
                                vertical_if_pair_H=np.median(obs_up),
                                pred_U_here=np.median(U[use, 2]),
                                east=np.median(v[:, 0]),
                                north=np.median(v[:, 1]),
                                up=np.median(v[:, 2]),
                                horizontal_los=np.median(h),
                                ramp_abs_p975=np.percentile(abs(dr), 97.5),
                                noise=sig,
                                U_lo_if_H20=(amp - bound) / np.median(v[:, 2]),
                                U_hi_if_H20=(amp + bound) / np.median(v[:, 2]),
                            )
                    stat.append(rec0)

    write("coastal_pixels", stat)
    check = pd.DataFrame(stat)
    ref = get("site_radar")
    np.testing.assert_array_equal(check.n, ref.n)
    np.testing.assert_allclose(check.vertical_if_pair_H, ref.vertical_if_pair_H, atol=1e-8)
    print(
        check.query("scene=='sb6' and kind=='locality' and radius==2 and mincoh==.1")[
            ["site", "n", "raw", "corrected", "vertical_if_pair_H"]
        ].to_string(index=False)
    )


def western():
    obs = Obs()
    local = []
    # Test one additional purely vertical Gaussian at a time. No offset or ramp is held fixed.
    P = project_precision(obs)
    for name in ["pair", "layered", "east", "west"]:
        p, G, x, M, info = model(name, obs)
        g = obs.project(G)
        a = g.T @ P
        c = Cone(info["local"])
        for ii, r in obs.c[obs.c.kind == "west"].iterrows():
            d = np.hypot((obs.p.lon - r.lon) * dx, (obs.p.lat - r.lat) * dy).values
            for width in [3.0, 8.0, 15.0]:
                col = np.exp(-((d[: obs.n] / width) ** 2)) * obs.vec[:, 2]
                # Use radar only for this added test, not GNSS at a different site.
                col[obs.m :] = 0
                Q = g.T @ P @ g + M
                f = a @ obs.d
                t = a @ col
                h = col @ P @ col
                u = col @ P @ obs.d
                # Profile out the signed amplitude, then restore it.
                xf = c.solve(Q - np.outer(t, t) / h, f - t * u / h)
                height = (u - t @ xf) / h

                def loss(amp):
                    z = c.solve(Q, f - amp * t)
                    diff = obs.d - g @ z - amp * col
                    return diff @ P @ diff + z @ M @ z

                J = loss(height)
                func = lambda amp: loss(amp) - J - 13.0
                width_search = max(0.4, 10 / np.sqrt(h))
                while min(func(height - width_search), func(height + width_search)) < 0:
                    width_search *= 2
                local.append(
                    dict(
                        model=name,
                        site=r.site,
                        idx=ii,
                        width=width,
                        peak_in_sample=col.max(),
                        fitted=height,
                        delta_J=loss(0.0) - J,
                        lower=brentq(func, height - width_search, height),
                        upper=brentq(func, height, height + width_search),
                        sigma_fixed=1 / np.sqrt(h),
                    )
                )
    write("west_anomaly", local)

    cols = ["fitted", "lower", "upper"]
    np.testing.assert_allclose(pd.DataFrame(local)[cols], get("west_anomaly")[cols], atol=0.0001)


if __name__ == "__main__":
    nearby()
    simultaneous()
    western()
