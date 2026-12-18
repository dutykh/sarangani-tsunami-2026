# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Station predictions, leave-one-out validation and moment penalties for P plus land."""
from time import perf_counter

import numpy as np

from files import DATA, N_NORTH, WORK, records, save_csv
from inversion import moment_stats, vr
from joint import CASES, Problem


def diagnostics():
    start = perf_counter()
    problem = Problem(next(c for c in CASES if c.name == "teleseismic_geodetic_4_windows"))
    g, d = problem.g["teleseismic"], problem.d["teleseismic"]
    names = problem.tele["stations"]
    nt = problem.tele["nt"]
    t = np.arange(nt) * problem.tele["dt_s"]
    x, xn = problem.solve(), problem.solve(N_NORTH)
    n = len(xn)
    full, north, south = g @ x, g[:, :n] @ xn, g[:, n:] @ x[n:]
    WORK.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(WORK / "p_traces.npz", station=names, time_s=t, observed=d.reshape(-1, nt),
                        full=full.reshape(-1, nt), north=north.reshape(-1, nt), south=south.reshape(-1, nt))
    sweep = []
    for w in (0., .1, .3, .6, 1., 1.5, 2., 3., 5., 10., 20.):
        xw = problem.solve(weight=w)
        m0, mw, pct = moment_stats(xw, problem.D)
        # For this diagnostic VR is in radar displacement units, before division by sigma.
        a = problem.static
        sweep.append(dict(weight=w, M0_1e20_Nm=m0/1e20, Mw=mw, south_percent=pct,
                          VR_teleseismic=vr(d, g @ xw), VR_radar=vr(a["di"], a["Gi"] @ xw)))
    save_csv(WORK / "moment_constraint.csv", sweep, 8)
    save_csv(WORK / "moment_constraint_full.csv", sweep)
    coords = {r["station"]: r for r in records(DATA / "station_geometry.csv")}
    rows = []
    for i, station in enumerate(names):
        sl = slice(i*nt, (i+1)*nt)
        keep = np.ones(len(d), dtype=bool)
        keep[sl] = False
        f, h = vr(d[sl], full[sl]), vr(d[sl], north[sl])
        fc = vr(d[sl], g[sl] @ problem.solve(keep=keep))
        hc = vr(d[sl], g[sl, :n] @ problem.solve(N_NORTH, keep=keep))
        rows.append(dict(**coords[station], VR_extended_plane=f, VR_ended_at_5N=h, gain=f-h,
                         left_out_VR_extended_plane=fc, left_out_VR_ended_at_5N=hc,
                         left_out_gain=fc-hc, southern_pulse_s=t[np.argmax(np.abs(south[sl]))]))
    save_csv(WORK / "teleseismic_stations.csv", rows, 8)
    print(f"{sum(r['left_out_gain']>0 for r in rows)}/{len(rows)} positive held-out gains, "
          f"{len(sweep)} moment penalties, {perf_counter()-start:.1f} s")


if __name__ == "__main__":
    diagnostics()

