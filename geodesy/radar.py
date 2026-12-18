# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Reduce the two public GSI scenes, compare both point sets and make the map data."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import json, os, subprocess
import numpy as np
import pandas as pd
from PIL import Image
from scipy.interpolate import RectBivariateSpline
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist
from scipy.optimize import least_squares
from scipy.ndimage import label
from scipy.stats import binned_statistic
from mechanics import xy, points, design
from land import BEAMS, rms
from elastic import Mesh, field
from records import read, get, RESULTS, write

LAMBDA = 299792458 / 1236500000


def convert(b, meta, RAD, tmp):
    out = {}
    for f in sorted(RAD.glob(b + "*.tif")):
        env = dict(os.environ, GDAL_PAM_ENABLED="NO", GDAL_NUM_THREADS="1")
        k = f.stem.split("_")[-1]
        raw = tmp / (b + "_" + k + ".bin")
        subprocess.run(["gdal_translate", "-q", "-of", "ENVI", f, raw], env=env, check=True)
        info = json.loads(subprocess.check_output(["gdalinfo", "-json", f], env=env))
        nx, ny = info["size"]
        x0, sx, rot, y0, rot2, sy = info["geoTransform"]
        reg = info["metadata"][""]["AREA_OR_POINT"]
        assert rot == rot2 == 0 and sy < 0 < sx and info["bands"][0]["noDataValue"] == 0
        assert "4326" in info["coordinateSystem"]["wkt"] and info["bands"][0]["type"] == "Float32"
        arr = np.fromfile(raw, dtype="<f4").reshape(ny, nx).astype(float)
        x = x0 + (np.arange(nx) + 0.5) * sx
        y = y0 + (np.arange(ny) + 0.5) * sy
        with Image.open(f) as im:
            assert np.array_equal(arr, np.asarray(im))
            tp = im.tag_v2[33922]
            shift = 0.5 if reg == "Area" else 0
            assert np.allclose(
                [tp[3] + shift * sx, tp[4] + shift * sy], [x[0], y[0]], rtol=0, atol=2e-12
            )
        if out:
            assert np.array_equal(x, out["lon"]) and np.array_equal(y, out["lat"])
        meta.append(
            dict(
                file=f.name,
                registration=reg,
                nx=nx,
                ny=ny,
                first_lon=x[0],
                first_lat=y[0],
                dx=sx,
                dy=sy,
                n_nonzero=np.sum(arr != 0),
            )
        )
        out["lon"], out["lat"] = x, y
        out[k] = np.where(arr != 0, arr, np.nan)
    return out


def replicate(b, a, plane, rows):
    x, y = a["lon"], a["lat"]
    U = np.where(a["cor"] >= 0.1, a["unw"], np.nan)
    j, i = np.where(np.isfinite(U) & (y[:, None] > 6.1))
    c = np.linalg.lstsq(np.c_[np.ones(len(i)), x[i] - 125, y[j] - 6], U[j, i], rcond=None)[0]
    off = np.nanmedian(U[y > 6.9])
    U = U - (c[0] + c[1] * (x - 125) + c[2] * (y[:, None] - 6) if plane else off)
    for d, box in ((0.02, (125.1, 125.5, 5.5, 5.95)), (0.06, (124.5, 126.2, 5.5, 7.5))):
        for lo in np.arange(box[0], box[1], d):
            for la in np.arange(box[2], box[3], d):
                if d > 0.02 and 125.1 <= lo < 125.5 and 5.5 <= la < 5.95:
                    continue
                idx = np.ix_((y >= la) & (y < la + d), (x >= lo) & (x < lo + d))
                v = U[idx]
                if v.size < 20 or np.isfinite(v).mean() < 0.3:
                    continue
                e, n = [np.nanmedian(a[k][idx]) for k in ["lose", "losn"]]
                med = np.nanmedian(v)
                rows.append(
                    dict(
                        scene=b,
                        lon=round(lo + d / 2, 4),
                        lat=round(la + d / 2, 4),
                        los_toward_m=round(-med / 1000, 4),
                        e=round(e, 4),
                        n=round(n, 4),
                        u=round(np.sqrt(max(0, 1 - e * e - n * n)), 4),
                        npix=np.isfinite(v).sum(),
                        mad_m=round(1.4826 * np.nanmedian(abs(v - med)) / 1000, 4),
                    )
                )
    return dict(
        scene=b,
        north61_count=len(i),
        range_intercept_mm=c[0],
        east_mm_deg=c[1],
        north_mm_deg=c[2],
        range_offset69_mm=off,
    )


def audit(b, a, summary, phase, jumps):
    x, y, e, n, c, u, p = [a[k] for k in ["lon", "lat", "lose", "losn", "cor", "unw", "int"]]
    los = -u / 1000
    h = np.hypot(e, n)
    assert np.nanmax(h) < 1
    inc = np.degrees(np.arcsin(h))
    heading = (np.degrees(np.arctan2(e, n)) + 90) % 360
    # Exclude tapered look components along mask boundaries. Preserve all other native vectors.
    raw = np.isfinite(los) & (c >= 0.1) & np.isfinite(h)
    j, i = np.where(raw)
    B = design(x[i], y[j])
    v = h[j, i]
    ok = v > 0.55
    for _ in range(3):
        cf = np.linalg.lstsq(B[ok], v[ok], rcond=None)[0]
        ok = abs(v - B @ cf) < 0.015
    mask = raw.copy()
    mask[j, i] = ok
    j, i = np.where(mask)
    k = np.argmax(los[j, i])
    out = dict(
        scene=b,
        raw=raw.sum(),
        look_rejected=raw.sum() - mask.sum(),
        used=len(i),
        lon_min=x[i].min(),
        lon_max=x[i].max(),
        lat_min=y[j].min(),
        lat_max=y[j].max(),
        max_toward_m=los[j[k], i[k]],
        max_lon=x[i[k]],
        max_lat=y[j[k]],
        coh_peak=c[j[k], i[k]],
        lambda_m=LAMBDA,
        norm_error=np.max(abs(e[mask] ** 2 + n[mask] ** 2 + np.sqrt(1 - h[mask] ** 2) ** 2 - 1)),
    )
    for name, w0 in [
        ("inc", inc),
        ("head", heading),
        ("e", e),
        ("n", n),
        ("up", np.sqrt(1 - h * h)),
    ]:
        for q in [0, 1, 50, 99, 100]:
            out[f"{name}_p{q}"] = np.percentile(w0[mask], q)
    wrap = lambda ang: np.angle(np.exp(1j * ang))
    for region, sel in [
        ("all_unw", np.isfinite(los)),
        ("used", mask),
        ("coh20", mask & (c >= 0.2)),
        ("coh40", mask & (c >= 0.4)),
        ("south", mask & (y[:, None] < 5.8)),
        ("tip", mask & (los > 1)),
    ]:
        use = sel & np.isfinite(p)
        if not use.any():
            continue
        for wl in [LAMBDA, 0.236, 299792458 / 1257500000, 299792458 / 1278500000, -LAMBDA]:
            d = wrap(p[use] + 4 * np.pi * los[use] / wl)
            z = np.mean(np.exp(1j * d))
            phase.append(
                dict(
                    scene=b,
                    region=region,
                    n=len(d),
                    wavelength_m=wl,
                    circular_mean_rad=np.angle(z),
                    resultant=abs(z),
                    rms_rad=rms(d),
                    median_abs_rad=np.median(abs(d)),
                    p95_abs_rad=np.percentile(abs(d), 95),
                    centered_rms_rad=rms(wrap(d - np.angle(z))),
                )
            )
    # A whole-range-cycle discontinuity in the unwrapped field is invisible in wrapped closure.
    bad = np.zeros_like(mask)
    for axis in [0, 1]:
        for lim in [0.1, 0.2, 0.4]:
            good = mask & (c >= lim)
            valid = np.diff(good.astype(int), axis=axis) == 0
            sl = [slice(None)] * 2
            sl[axis] = slice(1, None)
            valid &= good[tuple(sl)]
            diff = np.diff(los, axis=axis)
            flag = valid & (abs(diff) > LAMBDA / 4)
            if lim == 0.1:
                bad[tuple(sl)] |= flag
                sl[axis] = slice(None, -1)
                bad[tuple(sl)] |= flag
            jumps.append(
                dict(
                    scene=b,
                    coh_min=lim,
                    axis=["north_south", "east_west"][axis],
                    pairs=valid.sum(),
                    over_half_fringe=flag.sum(),
                    near_one_fringe=(flag & (abs(abs(diff) - LAMBDA / 2) < 0.02)).sum(),
                    p999_abs_m=np.percentile(abs(diff[valid]), 99.9),
                    max_abs_m=np.max(abs(diff[valid])),
                )
            )
    seg, num = label(bad, np.ones((3, 3)))
    out.update(
        adjacent_flagged_pixels=bad.sum(),
        flagged_groups=num,
        largest_group=np.bincount(seg.ravel())[1:].max(initial=0),
    )
    summary.append(out)
    print(
        b,
        {
            k: out[k]
            for k in ["used", "lat_min", "max_toward_m", "inc_p50", "head_p50", "largest_group"]
        },
    )
    a.update(mask=mask, flag=bad, inc=inc, heading=heading, obs=los, up=np.sqrt(1 - h * h))


def blocks(b, a):
    x, y = a["lon"], a["lat"]
    j, i = np.where(a["mask"])
    los = a["obs"][j, i]

    def node(iz, x0, y0, size):
        # Native-pixel support, trimmed only by the observation mask.
        if len(iz) < 20:
            return
        med = np.median(los[iz])
        mad = 1.4826 * np.median(abs(los[iz] - med))
        if size > 0.08 + 1e-8 or (
            size > 0.02 + 1e-8
            and (mad > 0.026 or y0 < 5.84 or (b == "sb7" and y0 < 6.12 and size > 0.04 + 1e-8))
        ):
            d = size / 2
            child = (x[i[iz]] >= x0 + d).astype(int) + 2 * (y[j[iz]] >= y0 + d)
            for q in range(4):
                yield from node(iz[child == q], x0 + (q % 2) * d, y0 + (q // 2) * d, d)
        else:
            jj, ii = j[iz], i[iz]
            e, n, up = [np.median(a[k][jj, ii]) for k in ["lose", "losn", "up"]]
            e, n, up = np.array([e, n, up]) / np.linalg.norm([e, n, up])
            yield dict(
                scene=b,
                lon=np.median(x[ii]),
                lat=np.median(y[jj]),
                obs=med,
                e=e,
                n=n,
                u=up,
                npix=len(iz),
                mad_m=mad,
                coh=np.median(a["cor"][jj, ii]),
                flagged=a["flag"][jj, ii].sum(),
                west=x0,
                south=y0,
                width_deg=size,
            )

    return list(node(np.arange(len(i)), 124.4, 5.0, 2.56))


def variogram(b, a, vg, stats):
    # Use disjoint 0.02 degree cells in a common far-field window. Estimate a trend for noise diagnosis only.
    x, y = a["lon"], a["lat"]
    j, i = np.where(a["mask"] & (y[:, None] > 6.6))
    df = pd.DataFrame(dict(lon=x[i], lat=y[j], v=a["obs"][j, i]))
    z = df.groupby([np.floor(x[i] * 50).astype(int), np.floor(y[j] * 50).astype(int)])
    r = z.median()[z.size() >= 20]
    B = design(r.lon, r.lat)
    d = pdist(points(r))
    edges = np.array(
        [0, 2.5, 3.5, 4.5, 6, 8, 10, 13, 16, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100]
    )
    for detrend in [False, True]:
        u = r.v.to_numpy()
        if detrend:
            u = u - B @ np.linalg.lstsq(B, u, rcond=None)[0]
        semiv = pdist(u[:, None]) ** 2 / 2 * 1e6
        vals, _, ix = binned_statistic(d, np.array([d, semiv]), statistic="mean", bins=edges)
        counts = np.bincount(ix, minlength=len(edges) + 1)[1:-1]
        keep = (counts > 30) & (vals[0] < 50)

        def model(p):
            return p[0] ** 2 + p[1] ** 2 * (1 - np.exp(-vals[0] / p[2]))

        res = least_squares(
            lambda p: (model(p) - vals[1])[keep], (5, 25, 12), bounds=([1, 1, 0.5], [80, 150, 100])
        )
        p = res.x
        stats.append(
            dict(
                scene=b,
                trend_removed_for_variogram=detrend,
                cells=len(r),
                nugget_mm=p[0],
                correlated_mm=p[1],
                decay_km=p[2],
                total_mm=np.hypot(*p[:2]),
                data_std_mm=u.std() * 1000,
            )
        )
        for h, g, f, n0, use in zip(*vals, model(p), counts, keep):
            vg.append(
                dict(
                    scene=b,
                    detrend=detrend,
                    lag_km=h,
                    semivariance_mm2=g,
                    fitted_mm2=f,
                    pairs=n0,
                    fit=use,
                )
            )
    print(stats[-1])


def map_data(b, a, folder):
    """Project the interpolated elastic field on native look vectors at all valid pixels."""
    p = get("pair")
    ramps = get("fit_ramps").query("model=='pair'")
    mesh = Mesh("pair", p.to_dict("records"))
    rows = []
    name = "pair"
    lon, lat = a["lon"], a["lat"]
    ok = a["mask"]
    j, i = np.where(ok)
    x, y = lon[i], lat[j]
    xx = np.linspace(lon.min(), lon.max(), 95)
    yy = np.linspace(lat.min(), lat.max(), 175)
    X, Y = np.meshgrid(xx, yy)
    u = field(mesh, X.ravel(), Y.ravel(), p.slip_m.to_numpy(float)).reshape(*X.shape, 3)
    los = np.zeros(len(i))
    vec = np.column_stack([a[k][ok] for k in ["lose", "losn", "up"]])
    for k in range(3):
        los += RectBivariateSpline(yy, xx, u[:, :, k]).ev(y, x) * vec[:, k]
    subset = np.random.default_rng(114).choice(len(x), size=1500, replace=False)
    exact = field(mesh, x[subset], y[subset], p.slip_m.to_numpy(float))
    err = los[subset] - np.sum(exact * vec[subset], axis=1)
    beta = ramps[ramps.scene == b][["intercept_m", "east_m_deg", "north_m_deg"]].values[0]
    pred = los + design(x, y) @ beta
    obs = a["obs"][ok]
    res = obs - pred
    north = y > 6.1
    rows.append(
        dict(
            model=name,
            scene=b,
            pixels=len(i),
            pixel_rms_mm=1000 * rms(res),
            validation_max_mm=max(abs(err)) * 1000,
            validation_rms_mm=rms(err) * 1000,
            signal_north61_rms_mm=1000 * rms(los[north]),
            signal_north61_absmax_mm=1000 * max(abs(los[north])),
            obs_lo=obs.min(),
            obs_hi=obs.max(),
            pred_lo=pred.min(),
            pred_hi=pred.max(),
            residual_lo=res.min(),
            residual_hi=res.max(),
        )
    )
    print(name, b, rows[-1]["pixel_rms_mm"], rows[-1]["validation_max_mm"], flush=True)
    # Keep the original float32 precision of the observation, in mm.
    # Pixels outside the retained interferogram are masked in both arrays.
    raw = np.where(ok, -a["unw"], np.nan).astype("f4")
    np.savez_compressed(folder / (b + "_observed.npz"), lon=lon, lat=lat, toward_mm=raw)
    img = np.full(ok.shape, np.nan)
    img[ok] = pred
    np.savez_compressed(folder / (b + "_predicted.npz"), predicted_m=img)
    # Additional native look vectors for the independent 2 km coastal check.
    loc = read("locations")
    tree = cKDTree(points(loc))
    near = tree.query(np.column_stack(xy(x, y)))[0] <= 2.00000001
    ix = np.ravel_multi_index((j[near], i[near]), ok.shape)
    np.savez_compressed(
        folder / (b + "_coast.npz"), index=ix, look=vec[near], coherence=a["cor"][ok][near]
    )
    return rows[0]


def reduce(source, folder):
    folder.mkdir(exist_ok=True, parents=True)
    meta = []
    summary = []
    phase = []
    jumps = []
    test = [[], []]
    cells = []
    stats = []
    vg = []
    checks = []
    for b in BEAMS:
        with TemporaryDirectory() as tmp:
            a = convert(b, meta, source, Path(tmp))
        if not set(["cor", "unw", "int", "lose", "losn"]).issubset(a):
            raise ValueError(f"Supply all five GSI GeoTIFFs of {b}")
        for k in range(2):
            replicate(b, a, k == 1, test[k])
        audit(b, a, summary, phase, jumps)
        cells += blocks(b, a)
        variogram(b, a, vg, stats)
        checks.append(map_data(b, a, folder))
    for name, v in [
        ("insar_ds_noramp", test[0]),
        ("insar_ds", test[1]),
        ("radar", cells),
        ("covariance", [r for r in stats if r["trend_removed_for_variogram"]]),
    ]:
        q = pd.DataFrame(v)
        write(folder / (name + ".csv"), q)
        pd.testing.assert_frame_equal(q, read(name), atol=1.0e-8, rtol=1.0e-7)
        print(name, len(q), "rows agree")
    for name, v in [
        ("fit_native", checks),
        ("variogram", vg),
        ("phase", phase),
        ("jumps", jumps),
        ("look", summary),
        ("registration", meta),
    ]:
        write(folder / (name + ".csv"), pd.DataFrame(v))
    expected = get("fit_native").query("model=='pair'")
    np.testing.assert_allclose(pd.DataFrame(checks).pixel_rms_mm, expected.pixel_rms_mm, atol=1e-7)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory with the ten descending GSI GeoTIFFs")
    parser.add_argument("--output", type=Path, default=RESULTS / "radar")
    args = parser.parse_args()
    reduce(args.source, args.output)
