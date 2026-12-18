# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Rescore the full geometry grid under the scalar moment constraint."""

import json
from functools import lru_cache
import numpy as np
import pandas as pd
from elastic import Mesh, field, slab, sheet
from mechanics import moments, Cone, slip, fitted, regular
from land import Obs, CV, quad
from records import GREENS, get, read, save

LAM = (0.0125, 0.05, 0.2, 0.8, 3.2, 12.8)
HYP = (125.056, 5.5994, 57.0)
CEN = (125.3661, 5.5996, 35.5)


def geom(kind, strike, dip, rake, lon=0, lat=5.54, top=3.5, fine=False):
    if kind == "slab":
        return pd.DataFrame(slab().patches)
    strike = float(strike) % 360
    if kind == "shallow":
        pivot = (lon, lat, 14 + top - 3.5)
        down0 = (3.5 - 14) / np.sin(np.deg2rad(dip))
        alongmid = -31
        length, width = 180, 36
        ni, nj = (15, 4) if fine else (10, 3)
    else:
        pivot = CEN if kind == "east" else HYP
        z0 = 25 if kind == "deep" else top
        down0 = (z0 - pivot[2]) / np.sin(np.deg2rad(dip))
        alongmid = -36
        length, width = 180, 90 if kind == "deep" else 120
        ni, nj = (
            ((12, 6) if fine else (9, 4)) if kind == "deep" else ((15, 10) if fine else (10, 6))
        )
    da, db = length / ni, width / nj
    aa = (np.arange(ni) - (ni - 1) / 2) * da + alongmid * np.sign(np.cos(np.deg2rad(strike)))
    dd = down0 + (np.arange(nj) + 0.5) * db
    assert 0 >= down0 >= -width or kind == "shallow"
    return pd.DataFrame(sheet(Mesh(kind), kind, *pivot, strike, dip, rake, aa, dd, da, db).patches)


def complete(p):
    p = p.copy().reset_index(drop=True)
    if "area_km2" not in p:
        p["area_km2"] = p.length_km * p.width_km
    if "sheet" not in p:
        p["sheet"] = "single"
    if "patch" not in p:
        p["patch"] = np.arange(len(p))
    assert np.all(p.depth_km > 0)
    return p


def material(p):
    return moments(p, read("rigidity"), slab() if p.sheet.iloc[0] == "slab" else None)


def sheet_design(args, obs):
    p = geom(*args)
    if args[0] == "slab":
        return p, np.load(GREENS / "slab_enu.npz")["enu"]
    fields = []
    for da in (-30.0, 30.0):
        mesh = Mesh(args[0], p.assign(rake=p.rake + da).to_dict("records"))
        fields.append(field(mesh, obs.p.lon, obs.p.lat))
    return p, np.concatenate(fields, axis=2)


@lru_cache(maxsize=12)
def deep(args, obs):
    return sheet_design(args, obs)


def assemble(args, obs):
    parts = [
        deep(tuple(a), obs) if a[0] == "deep" else sheet_design(a, obs) for a in json.loads(args)
    ]
    p = complete(pd.concat([a for a, b in parts], ignore_index=True))
    matrices = [np.split(b, 2, axis=2) for a, b in parts]
    return p, np.concatenate([g[k] for k in range(2) for g in matrices], axis=2)


def score(p, G, obs, cv):
    info = material(p)
    cap = Cone(info["local"])
    cv.grams(obs.project(G), obs.d)
    R, Z = regular(p)
    for lam in LAM:
        M = lam**2 * R + Z
        errors = [quad(cap.fit(b, M), e) for b, e in zip(cv.train, cv.test)]
        x = cap.fit(cv.full, M)
        s = slip(x)
        yield (
            dict(
                lam=lam,
                cv=sum(errors),
                chi=quad(x, cv.full),
                peak_m=s.max(),
                local=info["local"] @ s,
                M33=info["33"] @ s,
                **{f"fold{j}": v for j, v in enumerate(errors)},
            ),
            x,
        )


def model(name, obs):
    spec = get("selection").set_index("model").loc["pair" if name == "layered" else name]
    p, G = assemble(spec.args, obs)
    if name == "layered":
        G = np.load(GREENS / "layered_enu.npz")["enu"]
    info = material(p)
    cv = CV(obs)
    cv.grams(obs.project(G), obs.d)
    R, Z = regular(p)
    M = spec.lam**2 * R + Z
    x = Cone(info["local"]).fit(cv.full, M)
    return p, G, x, M, info


def main():
    obs = Obs()
    cv = CV(obs)
    other = CV(obs, 27, 9)
    results = []
    for rec in read("geometries").to_dict("records"):
        p, G = assemble(rec["args"], obs)
        results.extend(dict(**rec, **row) for row, x in score(p, G, obs, cv))
        if (rec["index"] + 1) % 50 == 0:
            print("Scored", rec["index"] + 1, flush=True)
    q = pd.DataFrame(results)
    save("search", q)
    ref = get("capped_search")
    cols = ["cv", "chi", "peak_m", "local"]
    print("Maximum differences", (q[cols] - ref[cols]).abs().max().to_dict())
    np.testing.assert_allclose(q[cols], ref[cols], atol=0.005, rtol=5e-6)
    selected = q.sort_values("cv").drop_duplicates("family")
    expect = get("selection").query("cap")
    np.testing.assert_array_equal(selected["index"], expect["index"])
    fitted_rows = []
    alternate = []
    scores = []
    for spec in selected.itertuples(index=False):
        name = spec.family
        p, G = assemble(spec.args, obs)
        row, x = min(score(p, G, obs, cv), key=lambda t: t[0]["cv"])
        fitted_rows.append(fitted(p, x).assign(model=name))
        scores.append(dict(**obs.evaluate(name, G @ x)[0], cv=row["cv"], peak_m=row["peak_m"]))
        alternate.extend(dict(model=name, **z) for z, _ in score(p, G, obs, other))
        print(name, row["cv"], scores[-1]["chi2"], flush=True)
        if name == "pair":
            lg = np.load(GREENS / "layered_enu.npz")["enu"]
            vals = pd.DataFrame([z for z, _ in score(p, lg, obs, cv)])
            np.testing.assert_allclose(vals.cv, get("layered_cv").cv, atol=0.005)
            save("layered_cv", vals)
    table = pd.DataFrame(scores)
    cols = ["sb6_wrms_mm", "sb7_wrms_mm", "GNSS_wrms_mm", "chi2"]
    np.testing.assert_allclose(
        table[cols], get("fit_misfits").iloc[:4][cols], atol=0.001, rtol=1e-5
    )
    np.testing.assert_allclose(pd.DataFrame(alternate).cv, get("alternate_cv").cv, atol=0.005)
    save("geometry", table)
    save("alternate_cv", alternate)
    save("candidates", pd.concat(fitted_rows))


if __name__ == "__main__":
    main()
