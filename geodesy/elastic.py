# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Half-space surface displacement in ENU. Lengths in the elastic kernels are metres."""

from dataclasses import dataclass, field
import numpy as np
from pyrocko.modelling import okada_ext
from records import DATA

MU = 33e9
ORIGIN = (125.25, 5.6)


# WGS84 radii of curvature at the local origin, metres per degree.
def degree_lengths(latitude):
    lat = np.deg2rad(latitude)
    e2 = 6.6943799901413165e-3
    w = np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return (np.pi / 180 * 6378137 * np.cos(lat) / w, np.pi / 180 * 6378137 * (1 - e2) / w**3)


XE, YN = degree_lengths(ORIGIN[1])


def xy(lon, lat):
    return (np.asarray(lon) - ORIGIN[0]) * XE, (np.asarray(lat) - ORIGIN[1]) * YN


def lonlat(e, n):
    return ORIGIN[0] + e / XE, ORIGIN[1] + n / YN


@dataclass
class Mesh:
    name: str
    patches: list = field(default_factory=list)
    triangles: list = field(default_factory=list)
    groups: list = field(default_factory=list)


def directions(strike, dip):
    s, d = np.deg2rad([strike, dip])
    return np.array([np.sin(s), np.cos(s), 0]), np.array(
        [np.cos(s) * np.cos(d), -np.sin(s) * np.cos(d), -np.sin(d)]
    )


def sheet(mesh, label, lon, lat, depth, strike, dip, rake, along, down, L, W):
    """Reference point lies on the sheet. Offsets are signed km from that point."""
    st, dd = directions(strike, dip)
    e, n = xy(lon, lat)
    anchor = np.array([e, n, -1000 * depth])
    for i, a in enumerate(along):
        for j, b in enumerate(down):
            center = anchor + 1000 * (a * st + b * dd)
            plon, plat = lonlat(*center[:2])
            mesh.patches.append(
                dict(
                    sheet=label,
                    i=i,
                    j=j,
                    lon=plon,
                    lat=plat,
                    depth_km=-center[2] / 1000,
                    strike=strike,
                    dip=dip,
                    rake=rake,
                    length_km=L,
                    width_km=W,
                    area_km2=L * W,
                )
            )
    return mesh


def slab():
    # Clip at the data mask. All actual model vertices are native 0.05-degree depth nodes.
    mesh = Mesh("cot_slab2")
    raw = np.loadtxt(DATA / "slab.csv", delimiter=",", skiprows=1)
    keep = (
        np.isfinite(raw[:, 2])
        & (raw[:, 0] >= 124.25)
        & (raw[:, 0] <= 125.65)
        & (raw[:, 1] >= 5.4)
        & (raw[:, 1] <= 6.10)
    )
    nodes = {}
    for x, y, z in raw[keep]:
        nodes[round(x * 20), round(y * 20)] = np.array([*xy(x, y), z * 1000])
    bins = {}
    for i, j in sorted(
        nodes.keys()
        | {(i - 1, j) for i, j in nodes}
        | {(i, j - 1) for i, j in nodes}
        | {(i - 1, j - 1) for i, j in nodes}
    ):
        corners = [nodes.get(k) for k in [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]]
        live = [c for c in corners if c is not None]
        if len(live) < 3:
            continue
        triangles = (
            [live] if len(live) == 3 else [[live[0], live[1], live[2]], [live[0], live[2], live[3]]]
        )
        key = ((j - 108) // 4, (i - 2485) // 5)
        bins.setdefault(key, []).extend(triangles)
    for (i, j), tris in sorted(bins.items()):
        tri = np.array(tris)
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        assert (normals[:, 2] > 0).all()
        area = np.linalg.norm(normals, axis=1) / 2
        if area.sum() < 12e6:
            continue
        center = np.average(tri.mean(axis=1), axis=0, weights=area)
        normal = normals.sum(axis=0)
        az = np.rad2deg(np.arctan2(normal[0], normal[1]))
        dip = np.rad2deg(np.arctan2(np.linalg.norm(normal[:2]), normal[2]))
        idx = len(mesh.patches)
        lon, lat = lonlat(*center[:2])
        mesh.patches.append(
            dict(
                sheet="slab",
                i=i,
                j=j,
                lon=lon,
                lat=lat,
                depth_km=-center[2] / 1000,
                strike=(az - 90) % 360,
                dip=dip,
                rake=97,
                length_km=np.nan,
                width_km=np.nan,
                area_km2=area.sum() / 1e6,
            )
        )
        mesh.triangles.extend(tri)
        mesh.groups.extend([idx] * len(tri))
    return mesh


def rect_arrays(mesh):
    geom = []
    slip = []
    for p in mesh.patches:
        e, n = xy(p["lon"], p["lat"])
        a = p["length_km"] * 500
        b = p["width_km"] * 500
        geom.append([n, e, p["depth_km"] * 1000, p["strike"], p["dip"], -a, a, -b, b])
        rake = np.deg2rad(p["rake"])
        slip.append([np.cos(rake), np.sin(rake), 0])
    return np.array(geom), np.array(slip)


def field(mesh, lon, lat, weights=None):
    """Return (receiver, ENU, patch) or the weighted sum (receiver, ENU)."""
    e, n = xy(np.ravel(lon), np.ravel(lat))
    z = np.zeros(len(e))
    if mesh.triangles:
        raise ValueError("For the triangular Slab2 mesh use the archived slab_enu.npz responses.")
    geom, slip = rect_arrays(mesh)
    if weights is not None:
        use = weights > 1e-10
        geom = geom[use]
        slip = slip[use] * weights[use, None]
    result = okada_ext.okada(
        geom,
        np.ascontiguousarray(slip),
        np.c_[n, e, z],
        MU,
        MU,
        nthreads=1,
        stack_sources=int(weights is not None),
    )
    if weights is None:
        result = result.transpose(1, 2, 0)
    enu = result[:, [1, 0, 2]].copy()
    enu[:, 2] *= -1
    return enu
