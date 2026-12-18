# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Tectonic setting and gauges of the 7 June 2026 Sarangani tsunami.

Panel (a) shows the region with the GEBCO 2025 bathymetry and every sea-level station that recorded
the tsunami, one marker per kind of station. Panel (b) shows the source region: bathymetric contours
every 500 m over the same depth shading, the aftershocks of magnitude 4 and more of the first two
weeks, the USGS epicentre, the W-phase and Global CMT centroids, the surface outlines of the fault
planes of the three earlier sources, the coastal uplift with its values, the horizontal GNSS offsets,
the tsunami field sites of the Moro Gulf coast and the sea-level stations inside the panel. An inset
in its empty south-western corner enlarges the tip of the peninsula with the uplift values, without
the aftershocks, the fault outlines and the seismological solutions that panel (b) shows there.
The names are placed by a small solver that keeps them off every marker, line, frame and other name;
the house overlap check then verifies the figure before it is written.

"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "style"))
import house_style as hs  # noqa: E402

import matplotlib  # noqa: E402
from matplotlib import font_manager

# Fix the two optical sizes independently of the order of font discovery.
font_manager.fontManager.ttflist.sort(
    key=lambda f: Path(f.fname).name not in ("lmroman9-regular.otf", "lmroman10-italic.otf")
)
from matplotlib import patheffects  # noqa: E402
from matplotlib.collections import LineCollection, PathCollection  # noqa: E402
from matplotlib.colors import LightSource, LinearSegmentedColormap, PowerNorm  # noqa: E402
from matplotlib.legend_handler import HandlerBase  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

plt = hs.plt

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
IOC = DATA / "comparison/inventory.csv"
AGENCIES = DATA / "field/tide_stations_agencies.csv"
OBSERVATIONS = HERE / "results/observations.csv"
AFTERSHOCKS = DATA / "aftershocks.csv"
UPLIFT = DATA / "field/coastal_uplift_phivolcs.csv"
GNSS = DATA / "field/gnss_offsets.csv"
FIELD = DATA / "field/tsunami_field_phivolcs.csv"
SOURCES = ROOT / "sources/early"
OUT = ROOT / "figures"

# Extents (degrees) of the two panels: west, east, south, north. Panel (a) reaches 1.6 S, where the
# Molucca Sea is wide enough for its name; panel (b) reaches 123.95 E to hold the field sites of the
# Moro Gulf coast, and 3.38 N so that the ridge is seen reaching Sangihe Island.
EXTENT_A = (118.7, 135.0, -1.6, 14.0)
EXTENT_B = (123.95, 126.3, 3.38, 6.8)
INSET = (125.12, 125.56, 5.20, 5.81)  # the tip of the peninsula, enlarged inside panel (b)

# The seismological solutions (USGS event us7000srb1; Global CMT).
EPICENTRE = (125.056, 5.5994)
WPHASE = (125.3661, 5.5996)
GCMT = (125.22, 5.57)
DART = ("DART 52405", 132.232, 12.992)

# Depth shading shared by both panels: one normalisation for the whole figure.
DEPTH_MAX = 8000.0
DEPTH_NORM = PowerNorm(gamma=0.6, vmin=0.0, vmax=DEPTH_MAX)
LAND = hs.SAND
HALO = [patheffects.withStroke(linewidth=1.3, foreground=hs.PAPER)]
GNSS_INCH_PER_METRE = 3.0  # a horizontal offset of 10 cm is drawn 0.3 in long
SCALE_TAIL = (125.92, 3.75)  # where the 10 cm scale arrow of panel (b) starts, in open water


def depth_colormap():
    """The house density map "cavity", stopped short of its darkest stops so that ink reads on it."""
    cavity = matplotlib.colormaps["cavity"]
    return LinearSegmentedColormap.from_list("bathymetry", cavity(np.linspace(0.0, 0.78, 256)))


CMAP = depth_colormap()


# ---------------------------------------------------------------- data
def rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def gebco(region):
    """Read elevation in metres on the GEBCO pixel centres."""
    with np.load(HERE / "results" / f"map_{region}.npz") as z:
        return z["lon"], z["lat"], z["elevation_m"].astype(float)


def stations():
    """Every sea-level station that recorded the tsunami, by kind. A gauge reported by two bodies
    (Davao by NAMRIA, Bitung and Talengen by BMKG) is the IOC gauge and is drawn once, as such.
    Peleliu is left out: no tsunami rises above its background."""
    ioc_names = {
        "TBSSI": "Talengen",
        "davo": "Davao",
        "bitu": "Bitung",
        "KMMSI": "Kema",
        "MRTMI": "Bere-Bere",
        "mala": "Malakal",
        "kame": "Kamesang",
        "imek": "Imekang",
    }
    ioc = {}
    for row in rows(IOC):
        if row["code"] in ioc_names:
            ioc[ioc_names[row["code"]]] = (float(row["lon"]), float(row["lat"]))
    kinds = {
        "IOC": [(name, *ioc[name]) for name in ioc_names.values()],
        "PHIVOLCS": [],
        "NAMRIA": [],
        "BMKG": [],
        "DART": [DART],
    }
    for row in rows(AGENCIES):
        if row["agency"] == "NAMRIA" and row["station"] == "Davao":
            continue
        kinds[row["agency"]].append((row["station"], float(row["lon"]), float(row["lat"])))
    bmkg_names = {
        "TAHUNA": "Tahuna",
        "LOLODA-HALMAHERABARAT": "Loloda",
        "ULUSIAU-SITARO": "Ulu Siau",
        "MELONGUANE-KEPULUANTALAUD": "Melonguane",
        "PALELEH": "Paleleh",
        "TANJUNGSIDUPA": "Tanjung Sidupa",
        "TERNATE": "Ternate",
    }
    seen = set()
    for row in rows(OBSERVATIONS):
        name = bmkg_names.get(row["station"])
        if row["agency"].startswith("BMKG") and name and name not in seen:
            seen.add(name)
            kinds["BMKG"].append((name, float(row["lon"]), float(row["lat"])))
    assert ("Paleleh", 121.955, 1.045) in kinds["BMKG"], "Paleleh must sit at 1.045 N"
    assert len(kinds["BMKG"]) == 7 and len(kinds["PHIVOLCS"]) == 6 and len(kinds["NAMRIA"]) == 4
    return kinds


def subfault_outline(path):
    """Surface projection of the union of the subfaults of a slip model. Each subfault is a rectangle
    of length L along strike and width W down dip, centred at the given point; its projection is the
    rectangle of half-sides L/2 along strike and (W/2) cos(dip) along the dip direction. The union is
    returned as the convex hull of the corners, after checking that the hull has the area of the
    subfaults, which tile one plane: the hull is then the union itself."""
    if path.suffix == ".fsp":
        text = path.read_text()
        table = np.array(
            [
                [float(v) for v in line.split()]
                for line in text.splitlines()
                if line.strip() and not line.startswith("%")
            ]
        )
        header = "\n".join(line for line in text.splitlines() if line.startswith("%"))

        def value(key):
            return float(re.search(rf"\b{key}\s*=\s*([-+0-9.eE]+)", header).group(1))

        lon, lat = table[:, 1], table[:, 0]
        strike = np.full(lon.size, value("STRK"))
        dip = np.full(lon.size, value("DIP"))
        length = np.full(lon.size, value("Dx"))
        width = np.full(lon.size, value("Dz"))
    else:
        table = np.loadtxt(path, delimiter=",", skiprows=1)
        lon, lat, strike, dip, length, width = (table[:, k] for k in (0, 1, 4, 5, 7, 8))
    km = 111.19492664455873  # km per degree of a great circle (mean radius 6371 km)
    corners, area = [], 0.0
    for x0, y0, phi, delta, ell, w in zip(lon, lat, np.deg2rad(strike), np.deg2rad(dip), length, width):
        along = np.array([np.sin(phi), np.cos(phi)])  # east, north components of the strike
        down = np.array([np.cos(phi), -np.sin(phi)])  # horizontal dip direction
        half = 0.5 * w * np.cos(delta)
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            east, north = a * 0.5 * ell * along + b * half * down
            corners.append((x0 + east / (km * np.cos(np.deg2rad(y0))), y0 + north / km))
        area += ell * w * np.cos(delta)
    corners = np.array(corners)
    hull = ConvexHull(corners * [km * np.cos(np.deg2rad(lat.mean())), km])
    assert abs(hull.volume - area) < 0.01 * area, (path.name, hull.volume, area)
    ring = corners[hull.vertices]
    return np.vstack([ring, ring[:1]])


def outlines():
    usgs = subfault_outline(SOURCES / "USGS_v1/complete_inversion.fsp")
    kk_usgs = subfault_outline(SOURCES / "KK_USGSGRID/slip.csv")
    best = subfault_outline(SOURCES / "KK_BEST/slip.csv")
    # The joint inversion on the USGS plane uses the USGS plane and grid: one outline serves both.
    assert usgs.shape == kk_usgs.shape and np.allclose(np.sort(usgs, 0), np.sort(kk_usgs, 0), atol=1e-9)
    return usgs, best


# ---------------------------------------------------------------- drawing primitives
def degrees(axis_name):
    def text(value, _position):
        if axis_name == "x":
            suffix = "E" if value > 0 else "W"
        else:
            suffix = "N" if value > 0 else ("S" if value < 0 else "")
        sign = r"$^\circ$" if plt.rcParams["text.usetex"] else "\u00b0"
        return f"{abs(value):g}{sign}{suffix}"

    return FuncFormatter(text)


def frame(axis, extent, xticks, yticks):
    west, east, south, north = extent
    axis.set_xlim(west, east)
    axis.set_ylim(south, north)
    axis.set_aspect(1.0 / np.cos(np.deg2rad(0.5 * (south + north))))
    axis.xaxis.set_major_locator(FixedLocator(xticks))
    axis.yaxis.set_major_locator(FixedLocator(yticks))
    axis.xaxis.set_major_formatter(degrees("x"))
    axis.yaxis.set_major_formatter(degrees("y"))
    for side in ("top", "right"):
        axis.spines[side].set_visible(True)
    for spine in axis.spines.values():
        spine.set_linewidth(0.7)
        spine.set_zorder(20)


def shaded_relief(lon, lat, elevation, exaggeration):
    """Colour by depth, lit from the north-west, with land in a flat neutral colour."""
    depth = np.clip(-elevation, 0.0, None)
    rgb = CMAP(DEPTH_NORM(depth))[..., :3]
    spacing = 1852.0 * 60.0 * (lat[1] - lat[0])
    light = LightSource(azdeg=315, altdeg=45)
    shaded = light.shade_rgb(
        rgb,
        elevation,
        vert_exag=exaggeration,
        dx=spacing * np.cos(np.deg2rad(lat.mean())),
        dy=spacing,
        blend_mode="soft",
        fraction=0.55,
    )
    shaded[elevation >= 0.0] = matplotlib.colors.to_rgb(LAND)
    return shaded


def background_mesh(axis, lon, lat, rgb):
    edges_x = np.concatenate([lon - 0.5 * (lon[1] - lon[0]), [lon[-1] + 0.5 * (lon[1] - lon[0])]])
    edges_y = np.concatenate([lat - 0.5 * (lat[1] - lat[0]), [lat[-1] + 0.5 * (lat[1] - lat[0])]])
    mesh = axis.pcolormesh(edges_x, edges_y, rgb, shading="flat", rasterized=True, zorder=0)
    mesh.set_gid("background-bathymetry")
    return mesh


def coastline(axis, lon, lat, elevation, smallest, width):
    """The zero contour of the elevation, without the islands smaller than `smallest` degrees."""
    contours = axis.contour(lon, lat, elevation, levels=[0.0])
    keep = [
        piece
        for path in contours.get_paths()
        for piece in path.to_polygons(closed_only=False)
        if np.ptp(piece[:, 0]) >= smallest or np.ptp(piece[:, 1]) >= smallest
    ]
    contours.remove()
    lines = LineCollection(
        keep, colors=hs.INK, linewidths=width, zorder=2, capstyle="round", joinstyle="round"
    )
    axis.add_collection(lines)
    return lines


def isobaths(axis, lon, lat, elevation, levels, smallest):
    """Bathymetric contours, drawn as background: names may sit on them, as on a chart."""
    smooth = gaussian_filter(elevation, 1.2)
    contours = axis.contour(lon, lat, -smooth, levels=levels)
    pieces, widths = [], []
    for level, path in zip(contours.levels, contours.get_paths()):
        for piece in path.to_polygons(closed_only=False):
            if np.ptp(piece[:, 0]) >= smallest or np.ptp(piece[:, 1]) >= smallest:
                pieces.append(piece)
                widths.append(0.45 if level % 1000 == 0 else 0.25)
    contours.remove()
    lines = LineCollection(pieces, colors=hs.SLATE, linewidths=widths, alpha=0.55, zorder=1)
    lines.set_gid("background-isobaths")
    axis.add_collection(lines)
    return lines


# Marker of each kind of station, site or solution: shape, size (pt), edge, face, edge width, layer.
STYLE = {
    "IOC": ("o", 4.6, hs.NAVY, "white", 0.9, 10),
    "PHIVOLCS": ("s", 4.2, hs.WINE, "white", 0.9, 10),
    "NAMRIA": ("D", 3.9, hs.TEAL, "white", 0.9, 10),
    "BMKG": ("p", 4.9, hs.OCHRE, "white", 0.9, 10),
    "DART": ("v", 5.2, hs.PLUM, "white", 1.0, 10),
    "epicentre": ("*", 9.5, hs.INK, "white", 0.8, 13),
    "wphase": ("P", 6.0, "white", hs.INK, 0.4, 12),
    "gcmt": ("X", 6.0, "white", hs.INK, 0.4, 12),
    "aftershock": ("o", 1.9, "none", hs.SLATE, 0.0, 5),
    "uplift": ("^", 4.4, hs.INK, hs.LILAC, 0.5, 9),
    "field": ("h", 4.6, hs.INK, hs.PLUM, 0.5, 9),
    "gnss": ("o", 2.6, hs.INK, hs.INK, 0.0, 9),
}


def mark(axis, kind, lon, lat):
    shape, size, edge, face, width, layer = STYLE[kind]
    return axis.scatter(
        np.atleast_1d(lon),
        np.atleast_1d(lat),
        s=size**2,
        marker=shape,
        facecolors=face,
        edgecolors=edge,
        linewidths=width,
        zorder=layer,
    )


def handle(kind, size=None):
    shape, default, edge, face, width, _ = STYLE[kind]
    return Line2D(
        [],
        [],
        linestyle="none",
        marker=shape,
        markersize=size or default,
        markeredgecolor=edge,
        markerfacecolor=face,
        markeredgewidth=width,
    )


def name(
    axis,
    text,
    anchor,
    offset,
    ha="left",
    va="center",
    size=6.5,
    style="normal",
    colour=hs.INK,
    rotation=0.0,
    coords="offset points",
):
    """A place or station name at `offset` from its anchor (points, or data coordinates), with a paper
    halo. Its leader line, when it has one, is drawn by the placer as an ordinary line beneath the
    markers, so that the overlap check sees it."""
    return axis.annotate(
        text,
        xy=anchor,
        xytext=offset,
        textcoords=coords,
        ha=ha,
        va=va,
        fontsize=size,
        fontstyle=style,
        color=colour,
        rotation=rotation,
        path_effects=HALO,
        zorder=15,
        annotation_clip=False,
    )


def degrees_per_inch(axis):
    """Degrees of longitude and of latitude per inch of paper in a map axes laid out by hand."""
    figure = axis.get_figure(root=True)
    box = axis.get_position()
    width_in, height_in = box.width * figure.get_figwidth(), box.height * figure.get_figheight()
    (x0, x1), (y0, y1) = axis.get_xlim(), axis.get_ylim()
    return (x1 - x0) / width_in, (y1 - y0) / height_in


def arrow(axis, tail, tip, length_pt, width=0.8):
    """An ink arrow drawn as a shaft and a closed triangular head, whose paths hold only real
    vertices; below 8 pt the head shrinks with the arrow, so that a short offset is not drawn as a
    full-sized head."""
    per_inch = np.asarray(degrees_per_inch(axis))
    tail, tip = np.asarray(tail, float), np.asarray(tip, float)
    run = (tip - tail) / per_inch  # inches
    length = np.hypot(*run)
    if length <= 0.0:
        return None
    along = run / length
    across = np.array([-along[1], along[0]])
    head = min(3.2, 0.4 * length_pt) / 72.0  # inches
    base = run - head * along
    corners = np.array([run, base + 0.5 * head * across, base - 0.5 * head * across])
    axis.plot(
        [tail[0], tail[0] + base[0] * per_inch[0]],
        [tail[1], tail[1] + base[1] * per_inch[1]],
        color=hs.INK,
        linewidth=width,
        solid_capstyle="butt",
        zorder=11,
    )
    axis.add_patch(
        Polygon(
            tail + corners * per_inch,
            closed=True,
            facecolor=hs.INK,
            edgecolor=hs.INK,
            linewidth=0.3,
            zorder=11,
        )
    )
    return None


class ArrowHandle:
    """Legend entry drawn as a short ink arrow."""


class HandlerArrow(HandlerBase):
    def create_artists(self, legend, original, xdescent, ydescent, width, height, fontsize, transform):
        y = -ydescent + 0.5 * height
        patch = FancyArrowPatch(
            (-xdescent, y),
            (-xdescent + width, y),
            arrowstyle="-|>,head_length=3.2,head_width=1.6",
            mutation_scale=1.0,
            linewidth=0.8,
            color=hs.INK,
            shrinkA=0.0,
            shrinkB=0.0,
            transform=transform,
        )
        return [patch]


# ---------------------------------------------------------------- placing the names
COMPASS = {"E": 0, "NE": 40, "N": 90, "NW": 140, "W": 180, "SW": 220, "S": 270, "SE": 320}
HERE_ = (0.0, 0.0, "center", "center", False, "offset points")  # centred on the anchor


def toward(angle, distance, leader):
    """A candidate `distance` points from the anchor in the direction `angle` (degrees from east);
    the name extends away from the anchor."""
    ux, uy = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    ha = "left" if ux > 0.3 else ("right" if ux < -0.3 else "center")
    va = "bottom" if uy > 0.3 else ("top" if uy < -0.3 else "center")
    return (ux * distance, uy * distance, ha, va, leader, "offset points")


def at(direction, distance=3.5, leader=False):
    return toward(COMPASS[direction], distance, leader)


def D(x, y, ha="center", va="center", leader=False):
    """A candidate whose text sits at (x, y) in degrees."""
    return (x, y, ha, va, leader, "data")


def dense(near=(3.5, 5.0, 7.0), leaders=(9, 12, 15, 19, 24, 30, 37, 45), count=24):
    """Positions around an anchor: close ones without leader, then leaders of growing length."""
    out = [
        toward(COMPASS[d], r, False) for r in near for d in ("E", "W", "N", "S", "NE", "NW", "SE", "SW")
    ]
    out += [toward(360.0 * k / count, r, True) for r in leaders for k in range(count)]
    return out


def spiral(step=3.0, rings=12):
    """Positions of an area name around its preferred centre, nearest first, without leader."""
    out = [HERE_]
    for r in range(1, rings + 1):
        n = 8 * r
        out += [
            (
                r * step * np.cos(2 * np.pi * k / n),
                r * step * np.sin(2 * np.pi * k / n),
                "center",
                "center",
                False,
                "offset points",
            )
            for k in range(n)
        ]
    return out


class Placer:
    """Places names where they touch no marker, no line, no frame and no other name, with leader lines
    that cross no other name, no other leader and no marker of a station or a site. Each name has a
    list of positions in order of preference; the box of a name is measured once and moved to each
    position. The names are placed from the most constrained to the freest, and a name left without
    a place may then move one name that blocks it, if that name finds another place."""

    def __init__(self, figure, axes):
        figure.canvas.draw()
        self.renderer = figure.canvas.get_renderer()
        self.px = figure.dpi / 72.0
        self.state = {axis: self.obstacles(axis) for axis in axes}
        self.templates = {}
        self.placed = []
        self.failures = []
        self.dropped = []

    def obstacles(self, axis):
        points, strict, paths = [], [], []
        for collection in axis.collections:
            if (collection.get_gid() or "").startswith("background") or not collection.get_visible():
                continue
            if isinstance(collection, PathCollection):
                xy = collection.get_offset_transform().transform(collection.get_offsets())
                sizes = np.broadcast_to(collection.get_sizes(), (len(xy),))
                radius = 0.5 * np.sqrt(sizes) * self.px
                small = bool(np.all(sizes < 3.0**2))  # the aftershocks
                points += [(x, y, r) for (x, y), r in zip(xy, radius)]
                strict += [not small] * len(xy)
            else:
                transform = collection.get_transform()
                paths += [transform.transform_path(p) for p in collection.get_paths()]
        paths += [line.get_transform().transform_path(line.get_path()) for line in axis.lines]
        paths += [patch.get_transform().transform_path(patch.get_path()) for patch in axis.patches]
        # Each path is split into plain polylines and tested on its own: intersects_bbox takes the
        # jump between the pieces of a compound path, and the stored vertex of a closing code, for
        # segments. The extents of the polylines make a quick first sieve.
        paths = [
            MPath(piece) for p in paths for piece in p.to_polygons(closed_only=False) if len(piece)
        ]
        extents = np.array([[*p.vertices.min(axis=0), *p.vertices.max(axis=0)] for p in paths]).reshape(
            -1, 4
        )
        return dict(
            points=np.array(points).reshape(-1, 3),
            strict=np.array(strict, bool),
            paths=paths,
            extents=extents,
            frame=axis.get_window_extent(self.renderer),
            forbidden=[],
        )

    def forbid(self, axis, other):
        """Keep the names of `axis` off the area covered by the axes `other` (an inset), with a margin."""
        box = other.get_window_extent(self.renderer)
        margin = 1.5 * self.px
        self.state[axis]["forbidden"].append(
            Bbox.from_extents(box.x0 - margin, box.y0 - margin, box.x1 + margin, box.y1 + margin)
        )

    def template(self, axis, text, anchor, ha, va, style):
        key = (id(axis), text, ha, va, tuple(sorted(style.items())))
        if key not in self.templates:
            note = name(axis, text, anchor, (0.0, 0.0), ha=ha, va=va, **style)
            note.update_positions(self.renderer)
            box = Text.get_window_extent(note, self.renderer)
            origin = axis.transData.transform(anchor)
            self.templates[key] = np.array([box.x0, box.y0, box.x1, box.y1]) - np.tile(origin, 2)
            note.remove()
        return self.templates[key]

    def statically_free(self, axis, box, leader, anchor):
        state = self.state[axis]
        frame, margin = state["frame"], 1.5 * self.px
        if (
            box.x0 < frame.x0 + margin
            or box.x1 > frame.x1 - margin
            or box.y0 < frame.y0 + margin
            or box.y1 > frame.y1 - margin
        ):
            return False
        if any(box.overlaps(region) for region in state["forbidden"]):
            return False
        if leader is not None and any(
            MPath([leader[0], leader[1]]).intersects_bbox(region, filled=False)
            for region in state["forbidden"]
        ):
            return False
        points = state["points"]
        if len(points):
            x, y, r = points.T
            if np.any((x + r > box.x0) & (x - r < box.x1) & (y + r > box.y0) & (y - r < box.y1)):
                return False
        e = state["extents"]
        near = np.flatnonzero(
            (e[:, 0] <= box.x1) & (e[:, 2] >= box.x0) & (e[:, 1] <= box.y1) & (e[:, 3] >= box.y0)
        )
        if any(state["paths"][k].intersects_bbox(box, filled=False) for k in near):
            return False
        if leader is not None and len(points):
            a, b = np.asarray(leader[0]), np.asarray(leader[1])
            strict = points[state["strict"]]
            if len(strict):
                d = distance_to_segment(strict[:, :2], a, b)
                away = np.hypot(strict[:, 0] - anchor[0], strict[:, 1] - anchor[1]) > 4.5 * self.px
                if np.any((d < strict[:, 2] + 0.8 * self.px) & away):
                    return False
        return True

    def options(self, spec):
        """The positions of a name that are free of the drawn elements: (candidate, text, box, leader)."""
        axis, anchor, style = spec["axis"], spec["anchor"], spec["style"]
        texts = [spec["texts"]] if isinstance(spec["texts"], str) else list(spec["texts"])
        anchor_px = axis.transData.transform(anchor)
        pad = 0.8 * self.px
        found = []
        for candidate in spec["candidates"]:
            dx, dy, ha, va, leader, coords = candidate
            origin = (
                axis.transData.transform((dx, dy))
                if coords == "data"
                else anchor_px + np.array([dx, dy]) * self.px
            )
            for text in texts:
                x0, y0, x1, y1 = self.template(axis, text, anchor, ha, va, style) + np.tile(origin, 2)
                box = Bbox.from_extents(x0 - pad, y0 - pad, x1 + pad, y1 + pad)
                segment = (
                    leader_segment(
                        Bbox.from_extents(x0, y0, x1, y1), anchor_px, 2.0 * self.px, 2.6 * self.px
                    )
                    if leader
                    else None
                )
                if self.statically_free(axis, box, segment, anchor_px):
                    found.append((candidate, text, box, segment))
                    break
        return found

    def blockers(self, axis, box, segment):
        """The placed names that a name at `box` with leader `segment` would touch."""
        out = []
        mine = MPath([segment[0], segment[1]]) if segment is not None else None
        for record in self.placed:
            if record["axis"] is not axis:
                continue
            theirs = (
                MPath([record["segment"][0], record["segment"][1]])
                if record["segment"] is not None
                else None
            )
            if (
                box.overlaps(record["box"])
                or (mine is not None and mine.intersects_bbox(record["box"], filled=False))
                or (theirs is not None and theirs.intersects_bbox(box, filled=False))
                or (
                    mine is not None
                    and theirs is not None
                    and mine.intersects_path(theirs, filled=False)
                )
            ):
                out.append(record)
        return out

    def commit(self, spec, option):
        candidate, text, box, segment = option
        dx, dy, ha, va, leader, coords = candidate
        axis = spec["axis"]
        line = None
        if segment is not None:
            ends = axis.transData.inverted().transform(np.array(segment))
            (line,) = axis.plot(
                ends[:, 0], ends[:, 1], color=hs.SLATE, linewidth=0.45, zorder=8, solid_capstyle="butt"
            )
        note = name(axis, text, spec["anchor"], (dx, dy), ha=ha, va=va, coords=coords, **spec["style"])
        record = dict(
            spec=spec, option=option, axis=axis, box=box, segment=segment, note=note, line=line
        )
        self.placed.append(record)
        spec["record"] = record
        return record

    def remove(self, record):
        record["note"].remove()
        if record["line"] is not None:
            record["line"].remove()
        self.placed.remove(record)
        record["spec"]["record"] = None

    def first_free(self, spec, exclude=None):
        for option in spec["options"]:
            if option is exclude:
                continue
            if not self.blockers(spec["axis"], option[2], option[3]):
                return option
        return None

    def solve(self, specs):
        for spec in specs:
            spec["options"] = self.options(spec)
            spec["record"] = None
        order = sorted(specs, key=lambda s: (s["optional"], len(s["options"])))
        left = []
        for spec in order:
            option = self.first_free(spec)
            if option is None:
                left.append(spec)
            else:
                self.commit(spec, option)
        for spec in left:  # repair: move one blocking name elsewhere
            done = False
            for option in spec["options"]:
                blocking = self.blockers(spec["axis"], option[2], option[3])
                if len(blocking) != 1:
                    continue
                other = blocking[0]
                other_spec, other_option = other["spec"], other["option"]
                self.remove(other)
                mine = self.commit(spec, option)
                moved = self.first_free(other_spec, exclude=other_option)
                if moved is not None:
                    self.commit(other_spec, moved)
                    done = True
                    break
                self.remove(mine)
                self.commit(other_spec, other_option)
            if done:
                continue
            label = spec["texts"] if isinstance(spec["texts"], str) else spec["texts"][0]
            if spec["optional"]:
                self.dropped.append(label)
                continue
            self.failures.append(label)
            fallback = spec["options"][0] if spec["options"] else None
            if fallback is None:
                candidate = spec["candidates"][0]
                texts = [spec["texts"]] if isinstance(spec["texts"], str) else list(spec["texts"])
                fallback = (candidate, texts[0], Bbox.from_extents(0, 0, 0, 0), None)
            self.commit(spec, fallback)


def distance_to_segment(points, a, b):
    ab = b - a
    t = np.clip(((points - a) @ ab) / max(ab @ ab, 1e-12), 0.0, 1.0)
    return np.hypot(*(points - (a + t[:, None] * ab)).T)


def leader_segment(box, anchor, pad, shrink):
    """The visible part of a leader: from the middle of the side of the name facing the anchor
    (`pad` away from the box) to `shrink` short of the anchor."""
    x, y = anchor
    if x < box.x0:
        start = np.array([box.x0 - pad, 0.5 * (box.y0 + box.y1)])
    elif x > box.x1:
        start = np.array([box.x1 + pad, 0.5 * (box.y0 + box.y1)])
    elif y < box.y0:
        start = np.array([min(max(x, box.x0), box.x1), box.y0 - pad])
    else:
        start = np.array([min(max(x, box.x0), box.x1), box.y1 + pad])
    direction = np.asarray(anchor, float) - start
    length = np.hypot(*direction)
    if length < 1e-9:
        return tuple(start), tuple(start)
    unit = direction / length
    return tuple(start), tuple(np.asarray(anchor, float) - shrink * unit)


# ---------------------------------------------------------------- the figure
def add_legend(figure, x, y):
    """The legend of both panels, its upper left corner at (x, y) in figure fractions."""
    handles = [
        handle("IOC"),
        handle("PHIVOLCS"),
        handle("NAMRIA"),
        handle("BMKG"),
        handle("DART"),
        handle("field"),
        ArrowHandle(),
        handle("epicentre"),
        handle("wphase"),
        handle("gcmt"),
        handle("aftershock", 2.6),
        Line2D([], [], color=hs.WINE, linestyle=hs.DASHES[1], linewidth=1.0),
        Line2D([], [], color=hs.OCHRE, linestyle=hs.DASHES[3], linewidth=1.0),
        handle("uplift"),
    ]
    labels = [
        "IOC coastal gauge",
        "PHIVOLCS gauge",
        "NAMRIA gauge",
        "BMKG gauge",
        "DART 52405",
        "Tsunami field site",
        "GNSS offset",
        "USGS epicentre",
        "W-phase centroid",
        "Global CMT centroid",
        "Aftershock",
        "USGS v1 and KK\non USGS plane",
        "KK best plane",
        "Coastal uplift site",
    ]
    return figure.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(x, y),
        ncol=2,
        frameon=False,
        handler_map={ArrowHandle: HandlerArrow()},
        handlelength=1.8,
        handletextpad=0.5,
        columnspacing=0.9,
        labelspacing=0.34,
        borderaxespad=0.0,
        borderpad=0.0,
    )


def legend_height(width):
    """Height in inches of the legend, drawn once on a scratch figure."""
    scratch = plt.figure(figsize=(width, 3.0), layout=None)
    legend = add_legend(scratch, 0.0, 1.0)
    scratch.canvas.draw()
    height = legend.get_window_extent(scratch.canvas.get_renderer()).height / scratch.dpi
    plt.close(scratch)
    return height


def draw_source(
    axis,
    lon,
    lat,
    z,
    extent,
    data,
    aftershocks=True,
    outlines=True,
    contours=True,
    solutions=True,
    coast_smallest=0.012,
):
    """The source region: depth shading, isobaths every 500 m, coastline, the aftershocks, the fault
    outlines, the uplift and field sites, the stations, the GNSS offsets and the seismological
    solutions, each where it falls inside `extent`."""
    west, east, south, north = extent
    keep_x = (lon > west - 0.06) & (lon < east + 0.06)
    keep_y = (lat > south - 0.06) & (lat < north + 0.06)
    lon, lat, z = lon[keep_x], lat[keep_y], z[np.ix_(keep_y, keep_x)]
    background_mesh(axis, lon, lat, shaded_relief(lon, lat, z, exaggeration=2.0))
    if contours:
        isobaths(axis, lon, lat, z, levels=np.arange(500.0, 6001.0, 500.0), smallest=0.04)
    coastline(axis, lon, lat, z, smallest=coast_smallest, width=0.4)
    axis.set_xlim(west, east)
    axis.set_ylim(south, north)
    axis.set_aspect(1.0 / np.cos(np.deg2rad(0.5 * (south + north))))

    def within(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        return (x > west) & (x < east) & (y > south) & (y < north)

    def plot_points(kind, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        xy = xy[within(xy[:, 0], xy[:, 1])]
        if len(xy):
            mark(axis, kind, xy[:, 0], xy[:, 1])

    if aftershocks:
        plot_points("aftershock", data["aftershocks"])
    if outlines:
        axis.plot(*data["usgs"].T, color=hs.WINE, linestyle=hs.DASHES[1], linewidth=1.0, zorder=7)
        axis.plot(*data["best"].T, color=hs.OCHRE, linestyle=hs.DASHES[3], linewidth=1.0, zorder=7)
    plot_points("uplift", [(k[1], k[2]) for k in data["sites"]])
    plot_points("field", data["field"])
    for kind in ("IOC", "PHIVOLCS", "NAMRIA", "BMKG"):
        plot_points(kind, [(e[1], e[2]) for e in data["kinds"][kind]])
    for (x0, y0), tip, length in data["arrows"]:
        if within(x0, y0):
            arrow(axis, (x0, y0), tip, length)
    plot_points("gnss", [a[0] for a in data["arrows"]])
    if solutions:
        plot_points("epicentre", [EPICENTRE])
        plot_points("wphase", [WPHASE])
        plot_points("gcmt", [GCMT])


def main():
    # Latin Modern through matplotlib's own text engine: the paper halo of a name and the name itself
    # are then drawn with the same glyphs (with LaTeX text, the halo route redraws the name in the
    # 10 pt design of the font, narrower than its measured box).
    hs.configure(family="latin-modern", usetex=False)
    kinds = stations()
    usgs_outline, best_outline = outlines()

    # Geometry, in inches: panel (a) on the left with the colour bar and the legend beneath it, panel
    # (b) on the right at full height. Each axes box has the aspect of its extent, so nothing stretches.
    width = hs.WIDTH
    left, gap, right, top, bottom = 0.40, 0.50, 0.04, 0.22, 0.20
    span_a, span_b = EXTENT_A[1] - EXTENT_A[0], EXTENT_B[1] - EXTENT_B[0]
    rise_a, rise_b = EXTENT_A[3] - EXTENT_A[2], EXTENT_B[3] - EXTENT_B[2]
    ratio_a = span_a * np.cos(np.deg2rad(0.5 * (EXTENT_A[2] + EXTENT_A[3]))) / rise_a
    ratio_b = span_b * np.cos(np.deg2rad(0.5 * (EXTENT_B[2] + EXTENT_B[3]))) / rise_b
    width_b = 2.62
    width_a = width - left - gap - right - width_b
    height_a, height_b = width_a / ratio_a, width_b / ratio_b
    # Beneath panel (a): its tick labels, the colour bar with its tick labels, then the legend.
    below_a = 0.32 + 0.07 + 0.22 + legend_height(width) + 0.03
    height = top + max(height_b + bottom, height_a + below_a)
    fig = plt.figure(figsize=(width, height), layout=None)
    base_a = height - top - height_a
    base_b = height - top - height_b
    left_b = left + width_a + gap
    ax_a = fig.add_axes([left / width, base_a / height, width_a / width, height_a / height])
    ax_b = fig.add_axes([left_b / width, base_b / height, width_b / width, height_b / height])
    # The inset sits in the empty south-western corner of panel (b), over the Celebes Sea.
    ratio_i = (
        (INSET[1] - INSET[0]) * np.cos(np.deg2rad(0.5 * (INSET[2] + INSET[3]))) / (INSET[3] - INSET[2])
    )
    width_i = 1.06
    height_i = width_i / ratio_i
    ax_i = fig.add_axes(
        [(left_b + 0.05) / width, (base_b + 0.05) / height, width_i / width, height_i / height]
    )

    # ---------------- panel (a): the region and the sea-level stations
    lon, lat, z = gebco("region")
    background_mesh(ax_a, lon, lat, shaded_relief(lon, lat, z, exaggeration=6.0))
    coastline(ax_a, lon, lat, z, smallest=0.2, width=0.3)
    frame(ax_a, EXTENT_A, [120, 125, 130], [0, 5, 10])
    ax_a.set_title("(a) Region and sea-level stations", loc="left", pad=4.0)
    west, east, south, north = EXTENT_B
    ax_a.add_patch(
        Rectangle(
            (west, south),
            east - west,
            north - south,
            fill=False,
            edgecolor=hs.INK,
            linewidth=0.8,
            zorder=8,
        )
    )
    for kind in ("IOC", "PHIVOLCS", "NAMRIA", "BMKG", "DART"):
        entries = kinds[kind]
        mark(ax_a, kind, [e[1] for e in entries], [e[2] for e in entries])
    mark(ax_a, "epicentre", *EPICENTRE)

    # ---------------- panel (b) and its inset: the source region
    after = rows(AFTERSHOCKS)
    sites = {}
    for row in rows(UPLIFT):
        sites.setdefault((row["site"], float(row["lon"]), float(row["lat"])), []).append(
            row["uplift_m"]
        )
    # The field sites of the Moro Gulf coast: Kalamansig, Lebak and Palimbang (Sultan Kudarat).
    field = [
        (float(r["lon"]), float(r["lat"]))
        for r in rows(FIELD)
        if r["lon"] and r["municipality"] in ("Kalamansig", "Lebak", "Palimbang")
    ]
    # GNSS stations with both horizontal components inside the panel (PDAV, north of it, lacks its
    # north component in the bulletin).
    gnss = [r for r in rows(GNSS) if r["source"] == "A" and r["north_m"] and float(r["lat"]) < north]
    per_inch = (span_b / width_b, rise_b / height_b)  # degrees per inch along each axis of (b)
    arrows = []
    for row in gnss:
        x0, y0 = float(row["lon"]), float(row["lat"])
        east_m, north_m = float(row["east_m"]), float(row["north_m"])
        tip = (
            x0 + east_m * GNSS_INCH_PER_METRE * per_inch[0],
            y0 + north_m * GNSS_INCH_PER_METRE * per_inch[1],
        )
        arrows.append(((x0, y0), tip, 72.0 * GNSS_INCH_PER_METRE * np.hypot(east_m, north_m)))
    data = dict(
        aftershocks=[(float(r["longitude"]), float(r["latitude"])) for r in after],
        usgs=usgs_outline,
        best=best_outline,
        sites=sites,
        field=field,
        kinds=kinds,
        arrows=arrows,
    )
    lon, lat, z = gebco("source")
    draw_source(ax_b, lon, lat, z, EXTENT_B, data)
    frame(ax_b, EXTENT_B, [124.0, 124.5, 125.0, 125.5, 126.0], [3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5])
    ax_b.set_title("(b) Source region", loc="left", pad=4.0)
    arrow(
        ax_b,
        SCALE_TAIL,
        (SCALE_TAIL[0] + 0.10 * GNSS_INCH_PER_METRE * per_inch[0], SCALE_TAIL[1]),
        72.0 * GNSS_INCH_PER_METRE * 0.10,
    )
    ax_b.add_patch(
        Rectangle(
            (INSET[0], INSET[2]),
            INSET[1] - INSET[0],
            INSET[3] - INSET[2],
            fill=False,
            edgecolor=hs.INK,
            linewidth=0.6,
            zorder=8,
        )
    )
    draw_source(
        ax_i,
        lon,
        lat,
        z,
        INSET,
        data,
        aftershocks=False,
        outlines=False,
        contours=False,
        solutions=False,
        coast_smallest=0.02,
    )
    ax_i.set_xticks([])
    ax_i.set_yticks([])
    for spine in ax_i.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
        spine.set_zorder(20)

    # ---------------- colour bar and legend beneath panel (a)
    bar_top = base_a - 0.32
    bar_axis = fig.add_axes(
        [(left + 0.62) / width, (bar_top - 0.07) / height, (width_a - 0.62) / width, 0.07 / height]
    )
    mappable = matplotlib.cm.ScalarMappable(norm=DEPTH_NORM, cmap=CMAP)
    bar = fig.colorbar(
        mappable, cax=bar_axis, orientation="horizontal", ticks=[0, 500, 2000, 4000, 6000, 8000]
    )
    bar.ax.set_xticklabels(["0", "0.5", "2", "4", "6", "8"])
    bar.ax.set_ylabel("Depth (km)", rotation=0, ha="right", va="center", labelpad=4.0)
    bar.outline.set_linewidth(0.5)
    bar.ax.tick_params(width=0.5, length=2.0, pad=1.5)
    add_legend(fig, 0.03 / width, (bar_top - 0.07 - 0.22) / height)

    place_names(fig, ax_a, ax_b, ax_i, kinds, gnss, sites)
    return fig


def place_names(fig, ax_a, ax_b, ax_i, kinds, gnss, sites):
    """Names of seas, places, stations and sites. Each has a list of positions laid out from the
    geography, followed for point names by a search around the anchor."""
    placer = Placer(fig, [ax_a, ax_b, ax_i])
    sea = dict(style="italic", colour=hs.SLATE, size=7.0)
    land = dict(size=7.0)
    small = dict(size=6.5)
    lookup = {(kind, n): (x, y) for kind, entries in kinds.items() for n, x, y in entries}
    specs = []

    def put(axis, texts, anchor, candidates, search=True, optional=False, **style):
        specs.append(
            dict(
                axis=axis,
                texts=texts,
                anchor=anchor,
                candidates=list(candidates) + (dense() if search else []),
                optional=optional,
                style=style,
            )
        )

    def L(x, y, ha="center", va="center"):
        return D(x, y, ha, va, True)

    # Panel (a): seas and features.
    put(
        ax_a,
        "Celebes Sea",
        (121.5, 3.75),
        [D(121.5, 3.75), D(121.4, 3.8)] + spiral(step=2, rings=6),
        search=False,
        **sea,
    )
    put(ax_a, "Philippine Sea", (131.2, 9.6), spiral(step=2, rings=6), search=False, **sea)
    # East of the rectangle, one column of names from Davao Gulf down to Melonguane.
    put(ax_a, "Davao Gulf", (125.75, 6.45), [L(127.0, 6.08, "left"), L(127.0, 6.05, "left")], **sea)
    put(ax_a, "Sangihe ridge", (125.6, 4.6), [L(127.1, 5.34, "left"), L(127.1, 5.32, "left")], **sea)
    put(
        ax_a, "Sangihe Island", (125.48, 3.75), [L(127.1, 4.55, "left"), L(127.1, 4.53, "left")], **land
    )
    put(
        ax_a,
        ["Moro Gulf", "Moro\nGulf"],
        (123.4, 6.95),
        spiral(step=1.0, rings=4) + [L(x, y) for x, y in ((122.7, 5.8), (122.5, 5.7), (122.8, 5.6))],
        **dict(sea, size=6.5),
    )
    put(
        ax_a,
        ["Molucca\nSea", "Molucca Sea"],
        (125.95, -0.66),
        [D(125.95, -0.66), D(125.9, -0.64)] + spiral(step=1.5, rings=6),
        search=False,
        **dict(sea, size=6.5),
    )
    # Panel (a): the stations.
    for texts, key, candidates in [
        ("Paleleh", ("BMKG", "Paleleh"), [D(121.75, 1.75, "right"), D(121.75, 1.8, "right")]),
        (
            "Kema",
            ("IOC", "Kema"),
            [D(125.40, 0.85, "left"), D(125.42, 0.82, "left"), D(125.40, 0.88, "left")],
        ),
        (
            ["Tanjung\nSidupa", "Tanjung Sidupa"],
            ("BMKG", "Tanjung Sidupa"),
            [L(123.1, 2.2), L(123.1, 2.25)],
        ),
        ("Bitung", ("IOC", "Bitung"), [D(125.55, 1.65, "left"), D(125.55, 1.68, "left")]),
        ("Ulu Siau", ("BMKG", "Ulu Siau"), [D(125.75, 2.96, "left"), D(125.75, 2.98, "left")]),
        ("Ternate", ("BMKG", "Ternate"), [L(129.3, 0.6, "left"), L(129.3, 0.5, "left")]),
        ("Loloda", ("BMKG", "Loloda"), [L(129.3, 1.45, "left"), L(129.3, 1.55, "left")]),
        ("Bere-Bere", ("IOC", "Bere-Bere"), [at("E"), at("NE")]),
        ("Melonguane", ("BMKG", "Melonguane"), [D(127.05, 3.79, "left"), D(127.05, 3.77, "left")]),
        ("Tawi-Tawi", ("NAMRIA", "Tawi-Tawi"), [D(119.25, 4.55, "left"), D(119.25, 4.5, "left")]),
        (
            "Zamboanga",
            ("PHIVOLCS", "Zamboanga"),
            [
                D(121.95, 7.3, "right"),
                D(121.95, 7.4, "right"),
                L(121.95, 7.6, "right"),
                L(122.0, 7.75, "right"),
            ],
        ),
        ("Pagadian", ("NAMRIA", "Pagadian"), [L(122.55, 9.0, "right"), L(122.6, 9.1, "right")]),
        ("Davao", ("IOC", "Davao"), [at("N"), L(126.9, 7.75, "left"), L(126.9, 7.85, "left")]),
        (
            "Mati",
            ("PHIVOLCS", "Mati"),
            [
                D(126.5, 6.85, "left"),
                D(126.55, 6.8, "left"),
                D(126.6, 6.78, "left"),
                at("E", 5),
                at("SE", 4),
            ],
        ),
        ("Tandag", ("PHIVOLCS", "Tandag"), [at("E", 4), at("NE", 4)]),
        ("Palau", ("IOC", "Malakal"), [D(134.0, 7.3, "right"), at("W", 5)]),
        ("DART 52405", ("DART", "DART 52405"), [at("S", 4), at("W", 4)]),
    ]:
        put(ax_a, texts, lookup[key], candidates, size=6.0)

    # Panel (b): places, stations and seas.
    for texts, anchor, candidates in [
        ("Lebak", (124.06, 6.64), [D(124.13, 6.66, "left"), D(124.13, 6.67, "left")]),
        (
            "Kalamansig",
            lookup["PHIVOLCS", "Kalamansig"],
            [D(124.13, 6.545, "left"), D(124.13, 6.535, "left")],
        ),
        ("Palimbang", (124.19, 6.21), [D(124.225, 6.25, "left", "bottom"), at("NE", 4)]),
        (
            "Kiamba",
            lookup["PHIVOLCS", "Kiamba"],
            [D(124.585, 5.93, "right"), D(124.58, 5.925, "right")],
        ),
        (
            "Maasim",
            lookup["PHIVOLCS", "Maasim"],
            [L(124.60, 5.80, "right"), L(124.60, 5.785, "right"), L(124.62, 5.79, "right")],
        ),
        ("Glan", (125.205, 5.82), [at("NW", 3), at("W", 3), at("N", 3)]),
        (["General Santos", "General\nSantos"], (125.17, 6.115), [L(125.45, 6.30), L(125.45, 6.32)]),
        (
            ["Jose Abad Santos", "Jose Abad\nSantos"],
            (125.64, 5.92),
            [at("E", 4), at("SE", 4), at("NE", 4)],
        ),
        ("Talengen", lookup["IOC", "Talengen"], [at("E", 4), at("SE", 4)]),
        ("Tahuna", lookup["BMKG", "Tahuna"], [at("W", 4), at("NW", 4)]),
        (
            "Sarangani Bay",
            (125.12, 5.95),
            [L(x, y) for x, y in ((124.98, 6.23), (124.95, 6.24), (124.98, 6.25))],
        ),
    ]:
        style = dict(sea, size=6.5) if texts == "Sarangani Bay" else small
        put(ax_b, texts, anchor, candidates, **style)
    gnss_spots = {
        "PMAI": [D(124.5, 6.13, "center", "bottom"), at("N", 3)],
        "PTCG": [at("W"), at("SW")],
        "PDIG": [D(125.29, 6.745, "right", "top"), at("SW"), at("W")],
        "PGEN": [at("W"), at("SW"), at("NW")],
    }
    for row in gnss:
        put(
            ax_b,
            row["station"],
            (float(row["lon"]), float(row["lat"])),
            gnss_spots[row["station"]],
            optional=True,
            size=6.0,
        )
    put(ax_b, "Celebes Sea", (124.4, 5.3), spiral(step=2, rings=8), search=False, **sea)
    put(
        ax_b,
        ["Davao Gulf", "Davao\nGulf"],
        (125.97, 6.45),
        spiral(step=1.5, rings=8),
        search=False,
        **sea,
    )
    put(ax_b, "Sangihe ridge", (125.80, 4.25), spiral(rings=5), search=False, **dict(sea, rotation=82))
    tip = SCALE_TAIL[0] + 0.10 * GNSS_INCH_PER_METRE * degrees_per_inch(ax_b)[0]
    put(
        ax_b,
        "Offset 10 cm",
        SCALE_TAIL,
        [
            D(tip, SCALE_TAIL[1] + 0.045, "right", "bottom"),
            D(tip, SCALE_TAIL[1] + 0.055, "right", "bottom"),
        ],
        search=False,
        size=6.5,
    )

    # The inset: the uplift values with the site names, in the open water around the tip.
    spots = {
        "Burias": [D(125.24, 5.715, "right"), D(125.238, 5.712, "right"), D(125.235, 5.72, "right")],
        "Pangyan": [L(125.2082, 5.62), L(125.2082, 5.615), L(125.2082, 5.625)],
        "Balangonan": [L(125.243, 5.50), L(125.243, 5.495), L(125.244, 5.505)],
        "Tagen": [L(125.24, 5.30), L(125.24, 5.295), L(125.245, 5.305)],
        "Tucal": [L(125.365, 5.30), L(125.365, 5.295), L(125.37, 5.30)],
        "Patuco": [L(125.487, 5.31), L(125.487, 5.305), L(125.486, 5.315)],
    }
    for (site, x, y), metres in sites.items():
        values = sorted(float(m) for m in metres if m)
        if not values:
            put(ax_i, [site], (x, y), spots[site], optional=True, **small)  # Burias: seen from space
            continue
        if len(values) == 1:
            texts = [f"{site}\n{values[0]:.1f} m", f"{site} {values[0]:.1f} m"]
        else:
            texts = [
                f"{site}\n{values[0]:.1f} to {values[-1]:.1f} m",
                f"{site} {values[0]:.1f} to {values[-1]:.1f} m",
            ]
        put(ax_i, texts, (x, y), spots[site], **small)
    put(
        ax_b,
        ["Sarangani Island", "Sarangani\nIsland"],
        (125.465, 5.50),
        [L(125.65, 5.47, "left"), L(125.65, 5.49, "left"), L(125.65, 5.75, "left")],
        **small,
    )
    put(
        ax_b,
        "Balut Island",
        (125.37, 5.40),
        [L(125.66, 5.06, "left"), L(125.66, 5.10, "left"), L(125.66, 5.00, "left")],
        **small,
    )

    placer.forbid(ax_b, ax_i)
    placer.solve(specs)
    if placer.failures:
        print("no free spot for:", ", ".join(placer.failures))
    if placer.dropped:
        print("left out, no free spot:", ", ".join(placer.dropped))


if __name__ == "__main__":
    figure = main()
    OUT.mkdir(parents=True, exist_ok=True)
    hs.save(figure, OUT / "fig_map.pdf")
