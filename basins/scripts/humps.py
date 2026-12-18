# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Build the single-hump cases or read the six-hour gauge records of the linear experiments."""

import argparse
import os
import re
import shutil
from pathlib import Path
import numpy as np
from scipy.io import netcdf_file
from scipy.signal import find_peaks
from common import ROOT, TAB, BASE, R, GEBCO, rows, writecsv, distance, gmtgrid, globe, interp

HUMPS = {"ridge52": (125.6125, 5.2), "ridge48": (125.6458333333, 4.8)}
STATIONS = ROOT.parent / "model-free/data/jagurs_stations.csv"
SETTINGS = """&params
gridfile="gridfile.dat"
maxgrdfn="zmax.grd"
vmaxgrdfn="vmax.grd"
tgstafn="gauges.txt"
dt=0.3
tend=21600.0
itmap=72000
tau=0.3
cf=-0.025
cfl=-0.025
coriolis=0
smooth_edges=0
c2p_all=1
def_bathy=0
plotgrd=-1
velgrd=0
speedgrd=0
multrupt=0
init_disp_interpolation=0
apply_kj_filter=0
hzdisp_effect=0
with_disp=0
min_depth=10.0
max_step=100
conv_val=1.0d-8
with_abc=1
nxa=20
nya=20
apara=0.055
timenest=1
check_arrival_time=0
check_arrival_height=0.01
procx=1
procy=1
itgrn=30
/
"""


def prepare():
    stations = rows(STATIONS)
    for key, (lon, lat) in HUMPS.items():
        case = TAB / "runs" / key
        case.mkdir(parents=True, exist_ok=True)
        if any(case.glob("tgs*")):
            raise FileExistsError(f"Gauge records present in {case}")
        lines = []
        for i in range(1, 7):
            k = f"SD{i:02d}"
            bathy = BASE / f"bathy.{k}.grd"
            x, y, h = gmtgrid(bathy)
            link = case / bathy.name
            if not link.is_symlink():
                link.symlink_to(os.path.relpath(bathy, case))
            if link.resolve() != bathy.resolve():
                raise ValueError(link)
            disp = case / f"gaussian.{k}.grd"
            shutil.copyfile(bathy, disp)
            val = np.exp(-((distance(x[None, :], y[:, None], lon, lat) / 27000) ** 2))
            val[h <= 0] = 0
            with netcdf_file(disp, "a", mmap=False) as f:
                f.variables["z"][:] = val[::-1].ravel()
                f.variables["z_range"][:] = [0, val.max()]
            lines.append(f"{k} {'SD01' if i <= 2 else 'SD02'} 1 {bathy.name} {disp.name}")
        (case / "gridfile.dat").write_text("\n".join(lines) + "\n")
        (case / "gauges.txt").write_text(
            str(len(stations))
            + "\n"
            + "".join(
                f"{float(s['model_lat']):.8f} {float(s['model_lon']):.8f} {s['id']} # {s['key']}\n"
                for s in stations
            )
        )
        (case / "tsun.par").write_text(SETTINGS)
        print(f"Prepared {case} with {len(stations)} gauges.")


FMT = re.compile(r"step=\s*(\d+)\s+t=\s*(\S+)\s+hz=\s*(\S+)")


def load_case(runs, name, n_expected=2400):
    st = rows(STATIONS)
    series = {}
    for r in st:
        p = runs / name / f"tgs{int(r['id']):06}"
        ln = p.read_text().splitlines()
        hd = re.search(r"depth=\s*([-+.\d]+)", ln[0])
        if not hd or abs(float(hd[1]) - float(r["depth_m"])) > 0.002:
            raise ValueError(f"wrong gauge depth {p}")
        entries = [FMT.search(line) for line in ln[1:] if line.strip() and not line.startswith(">")]
        if not all(entries):
            raise ValueError(f"malformed {p}")
        steps = np.array([int(m[1]) for m in entries])
        tt = np.array([float(m[2]) for m in entries])
        v = np.array([float(m[3]) for m in entries])
        if (
            len(tt) != n_expected
            or not np.array_equal(steps, 30 * np.arange(1, n_expected + 1))
            or not np.allclose(tt, 9 * np.arange(1, n_expected + 1))
            or not np.isfinite(v).all()
        ):
            raise ValueError(
                f"incomplete {p}: {len(v)} records, last {tt[-1] if len(tt) else np.nan} seconds"
            )
        series[r["key"]] = v
    root = TAB / "series"
    root.mkdir(exist_ok=True)
    np.savetxt(
        root / (name + ".csv"),
        np.column_stack((tt, *series.values())),
        delimiter=",",
        header="time_s," + ",".join(series),
        comments="",
        fmt="%.9g",
    )
    return tt / 60, series


def geometry():
    """Integrate the wet part of each SD02 Gaussian on the sphere."""
    x, y, depth = gmtgrid(BASE / "bathy.SD02.grd")
    lon, lat, elevation = globe(GEBCO)
    j0, j1 = np.searchsorted(lat, [3.6, 6.4])
    i0, i1 = np.searchsorted(lon, [124.1, 126.3])
    gebco = lon[i0:i1], lat[j0:j1], -elevation[j0:j1, i0:i1].astype(float)
    half_dy = (y[1] - y[0]) / 2
    areas = (
        R**2
        * np.deg2rad(x[1] - x[0])
        * (np.sin(np.deg2rad(y + half_dy)) - np.sin(np.deg2rad(y - half_dy)))
    )
    allrows = []
    for name, (cx, cy) in HUMPS.items():
        _, _, lift = gmtgrid(TAB / "runs" / name / "gaussian.SD02.grd")
        jj, ii = int(np.argmin(abs(y - cy))), int(np.argmin(abs(x - cx)))
        near = (x >= cx - 0.13) & (x <= cx + 0.13) & (depth[jj] > 0)
        shallow_i = np.flatnonzero(near)[np.argmin(depth[jj, near])]
        volume = np.sum(lift * areas[:, None]) / 1e9
        allrows.append(
            dict(
                source=name,
                source_lon=cx,
                source_lat=cy,
                sd02_nearest_depth_m=depth[jj, ii],
                gebco_interpolated_depth_m=float(interp(gebco, cx, cy)),
                model_peak_m=lift.max(),
                sd02_water_volume_km3=volume,
                fraction_full_plane_volume=volume / (np.pi * 27**2 / 1000),
                minimum_wet_lon_in_0p13deg=x[shallow_i],
                minimum_wet_depth_in_0p13deg_m=depth[jj, shallow_i],
            )
        )
    writecsv(TAB / "hump_geometry.csv", allrows)
    for row in allrows:
        print(row["source"], row["sd02_water_volume_km3"], "km³")


def analyse(series):
    """Four-centimetre crossing, first crest, strongest crest within one hour and unshifted samples."""
    path = ROOT.parent / "observations/data/comparison/TBSSI_rad_detided.csv"
    minutes, obs = np.loadtxt(path, delimiter=",", skiprows=1).T
    records = []
    for key in HUMPS:
        data = np.genfromtxt(series / (key + ".csv"), delimiter=",", names=True)
        t = data["time_s"] / 60
        if not np.array_equal(data["time_s"], 9 * np.arange(1, 2401)):
            raise ValueError(key)
        h = data["TBSSI"]
        cross = np.flatnonzero(h >= 0.04)[0]
        first = cross + find_peaks(h[cross:])[0][0]
        highest = np.argmax(h[t <= 60])
        record = dict(
            source=key,
            crossing_min=t[cross],
            first_crest_min=t[first],
            first_crest_m=h[first],
            highest_crest_1h_min=t[highest],
            highest_crest_1h_m=h[highest],
        )
        for sample in (94, 100):
            # The stated integer minutes refer to the nearest nine-second sample.
            index = np.argmin(abs(t - sample))
            record[f"nearest_{sample}min_min"] = t[index]
            record[f"model_{sample}min_m"] = h[index]
            record[f"interpolated_{sample}min_m"] = np.interp(sample, t, h)
            record[f"observed_{sample}min_m"] = np.interp(sample, minutes, obs)
        records.append(record)
        print(key, *(float(value) for value in list(record.values())[1:]))
    writecsv(TAB / "hump_talengen.csv", records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["prepare", "extract", "analyse"], default="analyse", nargs="?"
    )
    parser.add_argument("--runs", type=Path, default=TAB / "runs")
    args = parser.parse_args()
    TAB.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare":
        prepare()
        geometry()
    elif args.action == "extract":
        for name in HUMPS:
            load_case(args.runs, name)
        analyse(TAB / "series")
    else:
        analyse(ROOT / "data")


if __name__ == "__main__":
    main()
