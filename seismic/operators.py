# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Build the regional, teleseismic and land operators on the extended plane."""
import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import butter, sosfiltfilt

from files import DATA, MODELS, N_NORTH, NS, NTR, REG, WORK, records, save_csv
from inversion import WaveformNNLS, kron_LL
from okada85 import okada85

SOURCES = ("greens_plane_5.0-6.15N_d2.npz", "greens_plane_4.55-5.0N_d2.npz")
DROP = ("NFK", "GIRL", "FUTU")
RAKES = (45., 135.)


def geometry(nw):
    faults = records(MODELS / "subfaults_long_plane.csv")

    def col(name):
        return np.array([float(s[name]) for s in faults])

    lon, lat, dep = col("lon"), col("lat"), col("depth_sl_km")
    assert len(lat) == NS and np.array_equal(lat < 5, np.arange(NS) >= N_NORTH)
    # Planar Laplacian. The top is free and the sides and bottom are fixed.
    xyz = np.column_stack(((lon - lon.mean()) * 111.195 * math.cos(math.radians(lat.mean())),
                           (lat - lat.mean()) * 111.195, dep))
    distances = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
    lp = (distances < 1.2 * col("length_km")[:, None]).astype(float)
    np.fill_diagonal(lp, -4. + (dep < dep.min() + 1.))
    mu = np.where(col("depth_km") > 24., 72e9, 40e9)
    area = col("length_km") * col("width_km") * 1e6
    # This is a penalty on the sum of rake coefficients. Reported scalar
    # moments use the lengths of the resulting two-component slip vectors.
    mrow = np.repeat(mu * area, 2 * nw) / 10 ** (1.5 * 7.8 + 9.1)
    return dict(lon=lon, lat=lat, dep=dep, south=lat < 5, MU=mu, AREA=area, mrow=mrow,
                Lp=lp, NS=NS, NWIN=nw)


def openings(D):
    x = (D["lon"] - 125.056) * (111.195 * math.cos(math.radians(5.599)))
    y = (D["lat"] - 5.599) * 111.195
    distance = np.sqrt(x**2 + y**2 + (D["dep"] - 55.2)**2)
    return np.rint(distance / 3.).astype(int)[:, None] + 6 * np.arange(D["NWIN"])


def teleseismic(nw, count=25):
    """Preserve all four supplied windows. Delay the last by 6 to 24 s at each station."""
    with np.load(DATA / "tele_G_n4t6.npz") as f:
        nt, dt = int(f["nt"]), float(f["dt"])
        assert (nt, dt, f["nwin"], f["vr"], f["tau"]) == (300, 0.5, 4, 3., 6.)
        names, g, d = f["stations"], f["G"], f["d"]
    if count == 22:
        keep = ~np.isin(names, DROP)
        g, d, names = g[keep.repeat(nt)], d[keep.repeat(nt)], names[keep]
    assert len(names) == count
    if nw == 8:
        g4 = g.reshape(count, nt, NS * 2, 4)
        g8 = np.zeros((count, nt, NS * 2, nw))
        g8[:, :, :, :4] = g4
        for win in range(4, nw):
            shift = 12 * (win - 3)
            g8[:, shift:, :, win] = g4[:, :-shift, :, 3]
        g = g8.reshape(len(d), -1)
    return dict(Gt=g, dt=d, stations=names, nt=nt, dt_s=dt)


def waveforms(D, obs, folder):
    """Interpolate to 1 s, convolve with two 3-point boxes, filter, then delay."""
    nw = D["NWIN"]
    times = openings(D)
    stf = np.convolve(np.ones(3), np.ones(3)) / 9
    sos = butter(4, [float(obs["fmin"]), float(obs["fmax"])], btype="band", fs=1., output="sos")
    waves = np.zeros((*obs["d"].shape, NS * 2 * nw), np.float32)
    for name, offset in zip(SOURCES, (0, N_NORTH)):
        with np.load(folder / name) as f:
            assert np.array_equal(f["stations"], obs["stations"])
            g2, m0 = f["G2"], float(f["M0"])
        t = np.arange(NTR)
        for j, block in enumerate(g2):
            i = j + offset
            g = np.apply_along_axis(lambda v: np.interp(t, t[::2], v), -1, block)
            base = np.apply_along_axis(lambda v: np.convolve(v, stf)[:NTR], -1, g)
            base *= D["MU"][i] * D["AREA"][i] / m0
            base = sosfiltfilt(sos, base, axis=-1)
            for r in range(2):
                for m, shift in enumerate(times[i]):
                    waves[:, :, shift:, (2*i+r)*nw+m] = base[r, :, :, :NTR-shift]
    return waves


def regional(D, waves, obs, n, from_tele=False):
    """Estimate component lags on a plane of n patches, then apply them before thinning."""
    nw = D["NWIN"]
    cols = n * 2 * nw
    traces = waves[..., :cols]
    names, d = obs["stations"], obs["d"]
    intervals = list(zip(obs["win0"].astype(int), obs["win1"].astype(int) + 1))
    data, weights = [], []
    for k, (start, stop) in enumerate(intervals):
        trace = d[k, :, start:stop:2]
        weights.append(1.0 / max(np.abs(trace).max(), 1e-4))
        data.append((trace * weights[k]).ravel())
    dr = np.concatenate(data)
    if from_tele:
        tele = teleseismic(nw, 22)
        a, b = tele["Gt"], tele["dt"]
    else:
        a = np.vstack([(traces[k, :, start:stop:2] * weights[k]).reshape(-1, cols)
                       for k, (start, stop) in enumerate(intervals)])
        b = dr
    ll = kron_LL(D["Lp"][:n, :n], nw)
    x, _ = WaveformNNLS(a, ll, .1).solve(b)
    rows, lags, idx = [], [], []
    for k, (start, stop) in enumerate(intervals):
        lag = []
        for q in range(3):
            o = d[k, q, start:stop]
            p = traces[k, q, start:stop] @ x
            def score(delta):
                shifted = np.roll(p, delta)
                return np.dot(o, shifted) / (np.linalg.norm(shifted) + 1e-30)
            best = max(range(-40, 41), key=score)
            lag.append(best)
            samples = (np.arange(start, stop, 2) - best) % NTR
            rows.append(traces[k, q, samples] * weights[k])
        idx.append((names[k], len(samples), weights[k]))
        lags.append(dict(station=names[k], dist_km=f'{obs["dist_km"][k]:.0f}',
                         lag_Z_s=lag[0], lag_N_s=lag[1], lag_E_s=lag[2],
                         n_samples_2s=len(samples), unit_peak_weight=f"{weights[k]:.2f}"))
    return dict(Gr=np.vstack(rows), dr=dr, reg_idx=np.array(idx, dtype=str)), lags


def displacement(east, north, fault, rake):
    """Surface displacement at all sites for 1 m of slip on one patch."""
    phi, dip = map(math.radians, (float(fault["strike"]), float(fault["dip"])))
    length, width, zc = (float(fault[k]) for k in ("length_km", "width_km", "depth_km"))
    xh = np.array([math.sin(phi), math.cos(phi)])
    yh = np.array([-math.cos(phi), math.sin(phi)])
    c = -length / 2 * xh - width / 2 * math.cos(dip) * yh
    depth = zc + width / 2 * math.sin(dip)
    rx, ry = east - c[0], north - c[1]
    ux, uy, uz = okada85(rx*xh[0] + ry*xh[1], rx*yh[0] + ry*yh[1], depth, math.degrees(dip),
                         length, width, math.cos(math.radians(rake)), math.sin(math.radians(rake)))
    return np.column_stack((ux*xh[0] + uy*yh[0], ux*xh[1] + uy*yh[1], uz))


def land(nw):
    base = DATA / "land"
    gnss, = records(base / "coseismic_offsets.csv")
    radar = records(base / "insar_ds.csv")
    uplift = records(base / "uplift_points_for_inversion.csv")
    sites = [gnss]*3 + radar + uplift
    lon, lat = (np.array([float(s[k]) for s in sites]) for k in ("lon", "lat"))
    proj = np.vstack([np.eye(3), [[float(r[k]) for k in "enu"] for r in radar],
                      np.tile([0., 0., 1.], (len(uplift), 1))])
    g = np.empty((len(sites), NS, 2))
    for i, fault in enumerate(records(MODELS / "subfaults_long_plane.csv")):
        la, lo = float(fault["lat"]), float(fault["lon"])
        east = (lon - lo) * (111.195 * math.cos(math.radians(la)))
        north = (lat - la) * 111.195
        for r, rake in enumerate(RAKES):
            u = displacement(east, north, fault, rake)
            g[:, i, r] = [np.dot(v, w) for v, w in zip(u, proj)]
    gg, gi, gu = np.split(g.reshape(len(sites), -1).repeat(nw, axis=1), [3, 3 + len(radar)])
    return dict(Gg=gg, Gi=gi, Gu=gu, dg=np.array([float(gnss[f"d{k}_mm"])/1000 for k in "ENU"]),
                sg=np.array([max(float(gnss[f"s{k}_mm"]), 5.)/1000 for k in "ENU"]),
                di=np.array([float(r["los_toward_m"]) for r in radar]),
                si=np.array([max(float(r["mad_m"]), .03) for r in radar]),
                du=np.array([float(u["uplift_m"]) for u in uplift]),
                su=np.array([float(u["sigma_m"]) for u in uplift]))


def load_reg(nw=4, plane="full"):
    with np.load(WORK / f"regional_{nw}_{plane}.npz") as f:
        return dict(**geometry(nw), **f)


def build(nw, folder, greens):
    start = perf_counter()
    D = geometry(nw)
    WORK.mkdir(exist_ok=True, parents=True)
    with np.load(folder / "obs_regional.npz") as f:
        obs = dict(f)
    waves = waveforms(D, obs, greens)
    for plane, n in (("full", NS), ("north", N_NORTH), ("joint", NS)):
        op, lags = regional(D, waves, obs, n, from_tele=plane == "joint")
        np.savez(WORK / f"regional_{nw}_{plane}.npz", **op)
        name = "regional_lags" if (nw, plane) == (4, "full") else f"lags_{nw}_{plane}"
        save_csv(WORK / f"{name}.csv", lags)
        print(f"{nw} windows, {plane}, matrix {op['Gr'].shape}, {perf_counter()-start:.1f} s elapsed", flush=True)
        del op


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=int, choices=(4, 8), nargs="+", default=[4, 8])
    parser.add_argument("--obs", type=Path, default=REG)
    parser.add_argument("--greens", type=Path, default=REG)
    args = parser.parse_args()
    for windows in args.windows:
        build(windows, args.obs, args.greens)

