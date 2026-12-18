# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Regional waveform matrix at a specified rupture speed and 8 s source duration."""

from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt
from scipy.ndimage import convolve1d
from records import ROOT, read, GREENS
from mechanics import dx, dy, moments
from land import rms

REG = ROOT.parent / "seismic/data/regional"


@lru_cache(maxsize=1)
def common():
    p = read("long_mesh")
    data = np.load(REG / "obs_regional.npz", allow_pickle=False)
    g = []
    for j, filename in enumerate(
        ("greens_plane_5.0-6.15N_d2.npz", "greens_plane_4.55-5.0N_d2.npz")
    ):
        z = np.load(REG / filename, allow_pickle=False)
        assert np.array_equal(z["stations"], data["stations"])
        assert z["model"].item() == "ak135f_5s" and z["M0"].item() == 1.0e19
        # The time metadata were retained at the original rate when G2 was decimated.
        assert np.array_equal(z["t"], np.arange(1500)) and z["G2"].shape == (
            (240, 105)[j],
            2,
            11,
            3,
            750,
        )
        g.append(z["G2"])
    g = np.concatenate(g, axis=0)
    assert np.all(np.isfinite(g))
    # The supplied observations were filtered forwards and backwards without padding.
    sos = butter(
        4, [data["fmin"].item(), data["fmax"].item()], fs=0.5, btype="bandpass", output="sos"
    )
    g = sosfilt(sos, sosfilt(sos, g)[..., ::-1])[..., ::-1].copy()
    return p, data, g


def scale(p):
    return moments(p, read("rigidity"))["local"] * 10  # 10^20 N m per m / 10^19 N m


def delay(p, velocity):
    r = np.sqrt(
        ((p.lon - 125.056) * dx) ** 2 + ((p.lat - 5.5994) * dy) ** 2 + (p.depth_km - 55.2) ** 2
    ).values
    # Both files use 23:37:41. Account for one second to the catalogue origin.
    if velocity == 0:
        return np.full(len(p), 20.6)
    return 1.0 + r / velocity


def shifted(g, lag, duration):
    # Normalised symmetric triangle centred at lag + duration/2. Preserve the native 2 s sampling.
    n = round(duration / 4)
    w = np.r_[np.arange(1, n + 2), np.arange(n, 0, -1)] if n else np.ones(1)
    out = convolve1d(g, w / w.sum(), axis=-1, mode="constant") if n else g.copy()
    for i, t in enumerate((lag + duration * 0.5) / 2):
        a = int(np.floor(t))
        b = t - a
        tmp = out[i].copy()
        out[i, ..., :a] = 0
        out[i, ..., a:] = (1.0 - b) * tmp[..., : 750 - a]
        out[i, ..., a + 1 :] += b * tmp[..., : 749 - a]
    return out


def build(p, data, g, mu, velocity=3.0, duration=8.0):
    # Resolve the ±30° basis into the two orthogonal supplied rakes.
    # The same combination fixes the static, tsunami and regional models.
    M = np.deg2rad(np.array([60.0, 120.0]) - 45.0)
    V = np.stack([np.cos(M), np.sin(M)], axis=1)
    assert np.allclose(np.linalg.norm(V, axis=1), 1) and np.isclose(V[0] @ V[1], 0.5)
    lag = delay(p, velocity)
    if velocity == 0:
        lag -= duration / 2
    u = shifted(g, lag, duration)
    residual = []
    operators = []
    sites = []
    comp = []
    times = []
    t = np.arange(0, 1500, 2)
    for i, s in enumerate(data["stations"]):
        mask = (t >= data["win0"][i]) & (t <= data["win1"][i])
        r = t[mask]
        o = data["d"][i][:, r]
        pred = np.einsum("psct,ks,p->ctkp", u[:, :, i][:, :, :, mask], V, mu, optimize=True)
        residual.append(o.ravel())
        operators.append(pred.reshape(o.size, 2 * len(p)))
        sites.extend([s] * o.size)
        comp.extend(np.repeat(["Z", "N", "E"], len(r)))
        times.extend(np.tile(r, 3))
    X = np.vstack(operators)
    y = np.concatenate(residual)
    meta = pd.DataFrame(dict(station=sites, comp=comp, second=times, obs=y))
    meta["scale"] = meta.groupby("station").obs.transform(lambda z: rms(z))
    assert X.shape == (len(meta), 690) and np.isfinite(X).all()
    return X, meta


def stf(speed):
    p, data, g = common()
    op, table = build(p, data, g, scale(p), velocity=speed)
    meta = read("regional_samples")
    pd.testing.assert_frame_equal(table, meta, check_dtype=False, atol=1e-13)
    return op, meta


if __name__ == "__main__":
    op, m = stf(2.5)
    stations, ix = np.unique(m.station, return_inverse=True)
    factor = np.sqrt(len(ix) / (len(stations) * np.bincount(ix)[ix])) / m.scale.values
    z = np.c_[op, m.obs] * factor[:, None]
    ref = np.load(GREENS / "long.npz")["regional"]
    err = abs(z.T @ z / len(z) - ref).max()
    print("Regional rows", len(z), "maximum Gram matrix error", err)
    np.testing.assert_allclose(z.T @ z / len(z), ref, atol=1e-10)
