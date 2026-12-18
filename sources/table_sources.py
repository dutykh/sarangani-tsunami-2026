# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Integrate rigidity times slip over the fault and its portion south of 5° N."""
import csv
from math import cos, fsum, pi, radians, sin
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXTENDED = HERE / "extended"
RESULTS = HERE / "results"
META = [
    ("USGS_v1", "USGS v1", "Teleseismic", "USGS"),
    ("USGS_v2", "USGS v2", "Teleseismic", "USGS"),
    ("KK_USGSGRID", "KK, USGS plane", "Tele, GNSS, radar, uplift", "KK"),
    ("KK_BEST", "KK, best plane", "Tele, GNSS, radar, uplift", "12 × 3 s"),
    ("KK_S4", "KK, all data", "Tele, GNSS, radar, uplift, regional", "8 × 4 s"),
    ("R1", "R1", "Regional waves", "4 × 6 s"),
    ("R2", "R2", "Regional waves", "4 × 6 s"),
    ("TG", "Extended, tele + land", "Tele, GNSS, radar, uplift", "4 × 6 s"),
    ("ALL", "Extended, all data", "Tele, GNSS, radar, uplift, regional", "4 × 6 s"),
    ("land", "Two faults, land", "Radar scenes 6–7, GNSS", "Static"),
    ("double", "Two faults, joint", "Land + 6 tsunami gauges", "Static"),
    ("bend", "Two faults, bent", "Land + 6 tsunami gauges", "Static"),
    ("long", "Continued plane, joint", "Land + tsunami + regional", "Static (reg. fixed)"),
    ("long_north", "Continued plane, north", "Land + tsunami + regional", "Static (reg. fixed)"),
]
EXT = {"R1": "model_R1_regional_only", "TG": "model_tele_geodetic_no_regional",
       "ALL": "model_all_data"}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def patches(key):
    if key.startswith("USGS"):
        lines = (HERE / "early" / key / "complete_inversion.fsp").read_text().splitlines()
        mechanism = next(s.split() for s in lines if "Mech :" in s)
        strike = mechanism[mechanism.index("STRK") + 2]
        dip = mechanism[mechanism.index("DIP") + 2]
        if not any("Dx = 6 km  Dz = 6 km" in s for s in lines):
            raise ValueError("Expected 6 by 6 km subfaults")
        rows = [s.split() for s in lines if s.strip() and not s.startswith("%")]
        return [dict(lat=r[0], depth_km=r[4], slip_m=r[5], strike=strike, dip=dip,
                     length_km=6., width_km=6.) for r in rows]
    if key.startswith("KK"):
        return [{k.removesuffix("_deg"): v for k, v in r.items()}
                for r in read(HERE / "early" / key / "slip.csv")]
    if key in EXT:
        return [dict(r, depth_km=r["depth_sl_km"]) for r in read(EXTENDED / (EXT[key] + ".csv"))]
    if key == "R2":
        rows = read(EXTENDED / "subfaults_long_plane.csv")
        for p, r in zip(rows, read(EXTENDED / "abic_R2_long.csv"), strict=True):
            if (p["lon"], p["lat"]) != (r["lon"], r["lat"]):
                raise ValueError("Unmatched subfaults on the R2 plane")
            p.update(depth_km=p["depth_sl_km"], slip_m=r["slip_nnls_m"])
        return rows
    return read((HERE if key == "land" else HERE / "final") / key / "slip.csv")


# The tangent plane is centred at 5.6° N. Distances are in kilometres.
E2 = 6.6943799901413165e-3
DY = pi/180*6378.137*(1-E2)/(1-E2*sin(radians(5.6))**2)**1.5
LAYERS = [tuple(float(r[k]) for k in ("top_km", "bottom_km", "GPa"))
          for r in read(HERE / "rigidity.csv")]


def area(poly):
    return .5*abs(fsum(u*y-x*v for (u, v), (x, y) in zip(poly, poly[1:]+poly[:1])))


def clipped(poly, d):
    """Keep the half-plane where the affine function d is non-positive."""
    out = []
    for a, b in zip(poly, poly[1:] + poly[:1]):
        da, db = d(*a), d(*b)
        if da <= 0:
            out.append(a)
        if (da <= 0) != (db <= 0):
            f = da / (da-db)
            out.append((a[0]+f*(b[0]-a[0]), a[1]+f*(b[1]-a[1])))
    return out


def evaluate(p):
    lat, z, strike, dip, length, width, slip = (float(p[k]) for k in
        ("lat", "depth_km", "strike", "dip", "length_km", "width_km", "slip_m"))
    st, di = radians(strike), radians(dip)
    a, b, c = cos(st), -sin(st)*cos(di), sin(di)
    # Along-strike and down-dip coordinates preserve fault area.
    rect = [(-length/2, -width/2), (length/2, -width/2),
            (length/2, width/2), (-length/2, width/2)]

    def north(u, v):
        return (lat-5)*DY + u*a + v*b

    edge = 5 + min(north(*pt) for pt in rect)/DY
    total = south = size = 0.
    for lo, hi, mu in LAYERS:
        if z+c*width/2 <= lo or z-c*width/2 >= hi:
            continue
        band = clipped(clipped(rect, lambda u, v: lo-z-v*c), lambda u, v: z+v*c-hi)
        part = area(band)
        size += part
        total += mu * part
        south += mu * area(clipped(band, north))
    if abs(size-length*width) > 1.e-7 or slip < 0:
        raise ValueError("Check the depth range and slip convention")
    # GPa times km² times m divided by 10²⁰ N m.
    return total*slip*1.e-5, south*slip*1.e-5, edge, lat


def geometry(patches):
    planes = []
    for p in patches:
        angles = "/".join(f"{float(p[k]):g}" for k in ("strike", "dip", "rake0") if k in p)
        if angles not in planes:
            planes.append(angles)
    return " + ".join(planes)


def main():
    RESULTS.mkdir(exist_ok=True)
    table = [["Source", "Data", "Fault (°)", "South edge (°N)", "Windows", "M₀ (10²⁰ N m)", "South (%)"]]
    with (RESULTS / "moments.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "patches", "south_edge_deg_N", "south_centre_deg_N", "M0_1e20_Nm",
                    "M_south_1e20_Nm", "south_pct"])
        for key, label, data, windows in META:
            p = patches(key)
            totals, southern, edges, centres = zip(*(evaluate(row) for row in p))
            m, s = fsum(totals), fsum(southern)
            pct = 100*s/m
            if key == "long_north" and any(v > 0 and lat < 5 for v, lat in zip(totals, edges)):
                raise ValueError("Southern slip in the restricted model")
            w.writerow([key, len(p), min(edges), min(centres), m, s, pct])
            edge = f"{min(edges):.2f}" if key != "long_north" else "north of 5"
            table.append([label, data, geometry(p), edge, windows, f"{m:.2f}", f"{pct:.1f}" if pct else "0"])
    widths = [max(map(len, col)) for col in zip(*table)]
    text = "\n".join("  ".join(x.ljust(w) for x, w in zip(row, widths)).rstrip() for row in table)
    print(text)
    (RESULTS / "table_sources.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
