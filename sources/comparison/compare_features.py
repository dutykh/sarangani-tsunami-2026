# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Compare JAGURS gauge outputs with the Sarangani tsunami records, feature by feature.

The records are the IOC radar series of Talengen (TBSSI rad), Davao (davo ra2) and Bitung (bitu ras) and
the NDBC pressure series of DART 52405, read from the files distributed with the JAGURS cases
(tidegauges/<code>_<sensor>_raw.csv and dart/52405_2026.txt). Times are minutes after the origin,
7 June 2026 23:37:42 UTC. The relative times of the supplied tide-gauge files count from 23:37:41 UTC
and are converted. Every instrument samples once a minute on whole UTC minutes, that is at 0.3 min
past each whole minute after the origin, and the models are compared at these instrument minute marks.

Coastal records: harmonic tide (M2, S2, K1, O1, M4, S4, constants in tide_constants.csv), one-sample
spikes removed, gaps of at most two samples bridged, then the slow remainder removed by a normalized
Gaussian of standard deviation 37 min. DART 52405: the slow level is a fourth-order Butterworth
low-pass (140 min) of the 15 min and 1 min samples over four days; the remainder is bridged over the
seismic windows 0 to 45 min and 81 to 86 min, low-passed at 6 min and referred to its median over 48
to 75 min.

Models: the gauge history (0.4 s steps) is sampled every 0.1 min, the vertical motion of the instrument
is subtracted (it moves with the ground), and the same Gaussian is applied with the gaps of the record.
The DART model is delayed by 0.94692 min (frequency dispersion, elastic Earth, compressible and
stratified sea water, gravitational potential), then filtered as the DART record (140 min background,
the same seismic windows, 6 min low-pass, mean over 48 to 75 min). Three-hour filters serve all
features except the late Davao crest and trough and the Davao level at 187.3 min, which use four-hour
filters.

The script prints the feature table and, for each station, the time offset between model and record
that maximizes their correlation, searched over advances and delays from -15 to +15 min. A positive
offset delays the model.
"""
import argparse
import csv
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, signal
from scipy.interpolate import RegularGridInterpolator
from scipy.io import netcdf_file

HERE = Path(__file__).resolve().parent
ORIGIN = pd.Timestamp("2026-06-07 23:37:42")
SUPPLIED_ORIGIN = pd.Timestamp("2026-06-07 23:37:41")
DART_DELAY = 0.94692
SIGMA = 37
STATIONS = ("DART", "Talengen", "Davao", "Bitung")
SENSORS = {"Talengen": ("TBSSI", "rad"), "Davao": ("davo", "ra2"), "Bitung": ("bitu", "ras")}
UPLIFT_NAMES = {"DART": "DART 52405", "Talengen": "Talengen", "Davao": "Davao", "Bitung": "Bitung"}
# Instrument positions (latitude, longitude): IOC station metadata and the NCEI position of DART 52405.
INSTRUMENTS = {"DART": (12.991111, 132.239444), "Talengen": (3.590355, 125.566576),
               "Davao": (7.1537, 125.6629), "Bitung": (1.438944, 125.190431)}
# Gauge numbers of the three gauge files of the supplement.
SITES = {"original": {"DART": [5], "Talengen": [1], "Davao": [2], "Bitung": [3]},
         "corrected": {"DART": [5], "Talengen": [101], "Davao": [102], "Bitung": [3]},
         "both": {"DART": [5], "Talengen": [1, 2101], "Davao": [2, 2102], "Bitung": [3]}}
# Detection thresholds of the first lobes (metres) and the start of the DART search (minutes).
THRESHOLDS = {"Talengen": .03, "Davao": .05, "Bitung": .025, "DART": .0035}
SEARCH_START = {"DART": 75}
# Windows of the extrema (minutes), with the sign of the extremum; equal ends sample one minute mark.
WINDOWS = {
    "DART": {"first crest": (86, 97, 1), "first trough": (94, 104, -1)},
    "Talengen": {"at observed early crest": (34.3, 34.3, 1), "at observed late trough": (94.3, 94.3, -1),
                 "at observed late crest": (100.3, 100.3, 1), "early crest": (29, 39, 1),
                 "late trough lobe": (88, 99, -1), "late crest lobe": (95, 105, 1)},
    "Davao": {"first drawdown window": (23, 43, -1), "late packet crest": (120, 205, 1),
              "late packet trough": (120, 205, -1), "at observed late crest": (187.3, 187.3, 1)},
    "Bitung": {"late packet crest": (80, 115, 1), "late packet trough": (80, 115, -1),
               "at observed late crest": (101.3, 101.3, 1), "at observed late trough": (112.3, 112.3, -1)}}
# Rows of the table: station, feature, filter horizon (minutes), label.
ROWS = [
    ("DART", "first crest", 180, "First crest"),
    ("DART", "first trough", 180, "First trough"),
    ("Talengen", "at observed early crest", 180, "At 34.3 min"),
    ("Talengen", "at observed late trough", 180, "At 94.3 min"),
    ("Talengen", "at observed late crest", 180, "At 100.3 min"),
    ("Talengen", "early crest", 180, "Crest, 29-39 min"),
    ("Talengen", "late trough lobe", 180, "Trough, 88-99 min"),
    ("Talengen", "late crest lobe", 180, "Crest, 95-105 min"),
    ("Davao", "first drawdown window", 180, "Minimum, 23-43 min"),
    ("Davao", "first signed lobe", 180, "First signed lobe"),
    ("Davao", "following opposite lobe", 180, "Following opposite lobe"),
    ("Davao", "late packet crest", 240, "Late crest, 120-205 min"),
    ("Davao", "at observed late crest", 240, "At 187.3 min"),
    ("Davao", "late packet trough", 240, "Late trough, 120-205 min"),
    ("Bitung", "first signed lobe", 180, "First signed lobe"),
    ("Bitung", "following opposite lobe", 180, "Following opposite lobe"),
    ("Bitung", "late packet crest", 180, "Late crest, 80-115 min"),
    ("Bitung", "late packet trough", 180, "Late trough, 80-115 min"),
    ("Bitung", "at observed late crest", 180, "At 101.3 min"),
    ("Bitung", "at observed late trough", 180, "At 112.3 min")]
# Windows of the time-offset search (minutes).
OFFSET_WINDOWS = {"DART": (85, 110), "Talengen": (21, 110), "Davao": (23, 80), "Bitung": (47, 110)}
MAXLAG = 15


def minutes(horizon):
    """Instrument minute marks from 0.3 min to horizon - 0.7 min."""
    return np.round(np.arange(horizon) + .3, 2)


def mad(x):
    v = np.asarray(x, float)
    v = v[np.isfinite(v)]
    return 1.4826 * np.median(np.abs(v - np.median(v))) if len(v) else np.nan


def fill_short(y, maxspan):
    """Linear interpolation across gaps whose ends are at most maxspan samples apart."""
    finite = np.flatnonzero(np.isfinite(y))
    result = y.copy()
    for a, b in zip(finite[:-1][np.diff(finite) > 1], finite[1:][np.diff(finite) > 1]):
        if b - a <= maxspan:
            result[a + 1:b] = np.linspace(y[a], y[b], b - a + 1)[1:-1]
    return result


def read_constants(path):
    table = {}
    with open(path) as f:
        for row in csv.DictReader(line for line in f if not line.startswith("#")):
            entry = table.setdefault((row["code"], row["sensor"]), {"periods": [], "cos": [], "sin": []})
            value = float(row["value_m"])
            if row["term"] == "constant":
                entry["constant"] = value
            elif row["term"] == "spike_scale":
                entry["spike_scale"] = value
            elif row["term"] == "cosine":
                entry["periods"].append(float(row["period_min"]))
                entry["cos"].append(value)
            elif row["term"] == "sine":
                assert float(row["period_min"]) == entry["periods"][len(entry["sin"])]
                entry["sin"].append(value)
    return table


def harmonic_tide(constants, t):
    phase = 2 * np.pi * np.asarray(t)[:, None] / np.array(constants["periods"])
    return (constants["constant"] + np.cos(phase) @ np.array(constants["cos"])
            + np.sin(phase) @ np.array(constants["sin"]))


def coastal_record(folder, code, sensor, constants):
    """Cleaned residual on the instrument minute marks, with the flags of the measured samples."""
    data = pd.read_csv(Path(folder) / f"{code}_{sensor}_raw.csv")
    utc = (SUPPLIED_ORIGIN + pd.to_timedelta(data.min_after_origin, unit="min")).dt.round("s")
    series = pd.Series(data.sea_level_m.to_numpy(float), index=pd.DatetimeIndex(utc))
    series = series.groupby(level=0).median().sort_index().dropna()
    dt = np.median(np.diff(series.index.to_numpy()) / np.timedelta64(1, "m"))
    series = series[np.abs(series - series.median()) < 15]
    raw = series.groupby(series.index.round("min")).median()
    ix = pd.date_range(raw.index.min(), raw.index.max(), freq="min")
    y = raw.reindex(ix).to_numpy(dtype=float)
    t = (ix - ORIGIN).total_seconds().to_numpy() / 60
    # An isolated one-sample spike: far from the mean of its neighbours, which agree with each other.
    typical = constants["spike_scale"]
    spike = np.zeros(len(y), bool)
    if len(y) > 2:
        spike[1:-1] = ((np.abs(y[1:-1] - (y[:-2] + y[2:]) / 2) > max(12 * typical, 0.12))
                       & (np.abs(y[2:] - y[:-2]) < max(4 * typical, 0.035)))
    clean = y.copy()
    clean[spike] = np.nan
    fit = harmonic_tide(constants, t)
    inter = fill_short(clean, min(max(3, round(1.5 * dt)), 15))
    difference = inter - fit
    ok = np.isfinite(difference)
    den = ndimage.gaussian_filter1d(ok.astype(float), SIGMA, mode="constant")
    smooth = np.divide(ndimage.gaussian_filter1d(np.where(ok, difference, 0.0), SIGMA, mode="constant"),
                       den, out=np.full(len(den), np.nan), where=den > 0.32)
    residual = inter - (fit + smooth)
    measured = np.isfinite(y) & np.isfinite(clean) & ~spike
    frame = pd.DataFrame({"minute": t, "residual_m": residual, "measured": measured})
    return frame.set_index(np.round(t, 2))


def dart_record(path):
    """DART 52405 sea level on its minute marks: slow level removed, seismic windows bridged, 6 min low-pass."""
    rows = [s.split() for s in Path(path).read_text().splitlines() if s.startswith("2026 06")]
    table = pd.DataFrame(rows, columns="year month day hour minute second typ height".split()).astype(float)
    raw = pd.DataFrame({"utc": pd.to_datetime(table.iloc[:, :6].astype(int)), "typ": table.typ.astype(int),
                        "m": table.height}).sort_values(["utc", "typ"]).reset_index(drop=True)
    raw["minutes"] = (raw.utc - ORIGIN).dt.total_seconds() / 60
    valid = raw[raw.m < 9000]
    minute = valid[(valid.typ == 2) & (valid.utc.dt.second == 0)]
    quarter = valid[valid.typ == 1]
    gt = minute.minutes.to_numpy()
    level = minute.m.to_numpy()

    def lowpass(v, period):
        return signal.sosfiltfilt(signal.butter(4, 2 / period, output="sos"), v)

    combined = pd.concat([quarter, minute]).sort_values(["utc", "typ"]).drop_duplicates("utc", keep="last")
    u = np.arange(-2 * 1440 + 0.3, 2 * 1440 + 0.3)
    background = np.interp(gt, u, lowpass(np.interp(u, combined.minutes, combined.m), 140))
    z = (level - background) * 100
    seismic = ((gt >= 0) & (gt < 45)) | ((gt >= 81) & (gt <= 86))
    v = lowpass(np.interp(gt, gt[~seismic], z[~seismic]), 6)
    v -= np.median(v[(gt >= 48) & (gt <= 75)])
    frame = pd.DataFrame({"minute": gt, "residual_m": np.where(seismic, np.nan, v / 100)})
    frame["measured"] = frame.residual_m.notna()
    return frame.set_index(np.round(gt, 2))


def observed(record, horizon):
    signal_ = record.residual_m.where(record.measured)
    return signal_.reindex(minutes(horizon)).to_numpy()


def read_tgs(path):
    """Read a gauge in a case directory or through a zipfile.Path."""
    if isinstance(path, str):
        path = Path(path)
    return decode_tgs(path.read_text())

def decode_tgs(text):
    """Time (s), surface elevation (m), still-water depth (m) and grid of a JAGURS gauge file."""
    header, _, body = text.partition("\n")
    depth = float(re.search(r"depth=\s*([-+.\dEeDd]+)", header)[1].replace("D", "E"))
    grid = int(re.search(r"grid_id=\s*(\d+)", header)[1])
    pairs = re.findall(r"\bt=\s*(\S+)\s+hz=\s*(\S+)", body)
    values = np.array([[float(a.replace("D", "E")), float(b.replace("D", "E"))] for a, b in pairs])
    return values[:, 0], values[:, 1], depth, grid


def matched(station, dense, surface, up, horizon, record, delay):
    """Model on the instrument minute marks, through the filter of the record."""
    extended = np.arange(-180, horizon) + .3
    lag = delay if station == "DART" else 0.
    level = np.interp(extended - lag, dense, surface, left=0.) - up * (extended > 0)
    if station == "DART":
        def lowpass(v, period):
            return signal.sosfiltfilt(signal.butter(4, 2. / period, output="sos"), v)
        padded = np.pad(level, (180, 180), mode="reflect")
        high = level - lowpass(padded, 140)[180:-180]
        available = ~(((extended >= 0) & (extended < 45)) | ((extended >= 81) & (extended <= 86)))
        complete = np.interp(extended, extended[available], high[available])
        result = lowpass(complete, 6)
        result -= result[(extended >= 48) & (extended <= 75)].mean()
    else:
        # The temporal mask of the record enters the normalized Gaussian of the model.
        mask = record.residual_m.reindex(np.round(extended, 2)).notna().to_numpy()
        den = ndimage.gaussian_filter1d(mask.astype(float), SIGMA, mode="constant")
        slow = ndimage.gaussian_filter1d(np.where(mask, level, 0.), SIGMA, mode="constant")
        result = level - np.divide(slow, den, out=np.zeros_like(slow), where=den > .01)
    return result[extended > 0]


def extremum(curve, t, start, stop, sign):
    use = np.flatnonzero((t >= start - 1e-8) & (t <= stop + 1e-8) & np.isfinite(curve))
    if not len(use):
        return np.nan, np.nan
    i = use[np.argmax(sign * curve[use])]
    return float(curve[i]), float(t[i])


def lobes(station, t, z):
    """First two successive samples of one sign beyond the threshold, then the two lobes that follow."""
    threshold = THRESHOLDS[station]
    start = SEARCH_START.get(station, 0)
    use = np.flatnonzero((t[:-1] >= start) & np.isfinite(z[:-1]) & np.isfinite(z[1:])
                         & (abs(z[:-1]) >= threshold) & (abs(z[1:]) >= threshold) & (z[:-1] * z[1:] > 0))
    if not len(use):
        return {}
    i = use[0]
    initial = np.sign(z[i])
    groups, which = [[], []], 0
    for j in range(i, min(i + 60, len(z))):
        if not np.isfinite(z[j]):
            break
        if initial * z[j] < 0:
            which = 1
        elif which == 1 and initial * z[j] > 0:
            break
        groups[which].append(j)
    found = {"threshold onset": (float(z[i]), float(t[i]))}
    for label, inds in zip(("first signed lobe", "following opposite lobe"), groups):
        if inds:
            k = inds[np.argmax(np.abs(z[inds]))]
            found[label] = (float(z[k]), float(t[k]))
    return found


def features(station, curve, t, horizon):
    found = lobes(station, t, curve)
    for name, (lo, hi, sign) in WINDOWS[station].items():
        if hi <= horizon:
            found[name] = extremum(curve, t, lo, hi, sign)
    return found


def correlation(x, y):
    if len(x) < 4 or np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def best_offset(o, s, t, start, end):
    """Offset in whole minutes maximizing the correlation, on the same record samples for every offset."""
    mask = (t >= start) & (t <= end) & np.isfinite(o) & np.isfinite(s)
    lags = np.arange(-MAXLAG, MAXLAG + 1)
    # A positive lag delays the model: the value compared at t is s(t - lag).
    shifts = np.stack([np.interp(t - lag, t, s, left=np.nan, right=np.nan) for lag in lags])
    common = mask & np.all(np.isfinite(shifts), axis=0)
    cc = np.array([correlation(o[common], row[common]) for row in shifts])
    if not np.isfinite(cc).any():
        return np.nan, np.nan, correlation(o[mask], s[mask]), int(common.sum())
    k = int(np.nanargmax(cc))
    return int(lags[k]), float(cc[k]), correlation(o[mask], s[mask]), int(common.sum())


def check_offsets():
    """Shifts of -6 and +5 min applied to a test wave must be recovered exactly."""
    t = minutes(180)
    wave = lambda x: np.exp(-((x - 78) / 3.2) ** 2) - .35 * np.exp(-((x - 88) / 8) ** 2)
    for delay in (-6, 5):
        o, s = wave(t), wave(t + delay)
        o[(t > 109) & (t < 114)] = np.nan
        s[t > 140] = np.nan
        lag, r, _, _ = best_offset(o, s, t, 40, 140)
        if lag != delay or r < .9999999:
            raise AssertionError("time-offset search failed its test")


def read_uplift_table(path):
    table = {}
    with open(path) as f:
        for row in csv.DictReader(line for line in f if not line.startswith("#")):
            table[row["source"], row["station"]] = float(row["vertical_displacement_m"])
    return table


def read_grid(path):
    with netcdf_file(path, "r", mmap=False) as nc:
        nx, ny = nc.variables["dimension"][:]
        x = np.linspace(*nc.variables["x_range"][:], nx)
        y = np.linspace(*nc.variables["y_range"][:], ny)
        z = nc.variables["z"][:].reshape(ny, nx)[::-1].astype(float)
    return x, y, z


def uplift_from_grids(folder):
    """Bilinear interpolation on the finest of the six grids that contains each instrument."""
    grids = {n: read_grid(Path(folder) / f"disp.SD{n:02d}.000.grd") for n in range(1, 7)}
    values = {}
    for station, (lat, lon) in INSTRUMENTS.items():
        inside = [(round(x[1] - x[0], 8), n) for n, (x, y, _) in grids.items()
                  if x[0] - 1e-8 <= lon <= x[-1] + 1e-8 and y[0] - 1e-8 <= lat <= y[-1] + 1e-8]
        x, y, z = grids[min(inside)[1]]
        values[station] = float(RegularGridInterpolator((y, x), z, bounds_error=False, fill_value=0)((lat, lon)))
    return values


def instrument_uplift(spec, table):
    if spec == "none":
        return {s: 0. for s in STATIONS}
    if Path(spec).is_dir():
        return uplift_from_grids(spec)
    if any(source == spec for source, _ in table):
        return {s: table[spec, UPLIFT_NAMES[s]] for s in STATIONS}
    raise SystemExit(f"Unknown instrument uplift '{spec}': give a source of the uplift table, a folder of "
                     "displacement grids or none.")


def parse_sites(spec):
    if spec in SITES:
        return SITES[spec]
    sites = {}
    for item in spec.split(","):
        station, numbers = item.split("=")
        sites[station.strip()] = [int(n) for n in numbers.split("+")]
    unknown = set(sites) - set(STATIONS)
    if unknown:
        raise SystemExit(f"Unknown stations {sorted(unknown)}; use {', '.join(STATIONS)}.")
    return sites


def site_label(station, depth):
    return f"{station}, {depth:.2f} m" if station in ("Talengen", "Davao") else station


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", nargs="?", default=HERE / "records", help="folder holding tidegauges/ and dart/ as distributed with the JAGURS cases")
    parser.add_argument("--run", nargs=4, action="append", default=[], metavar=("LABEL", "FOLDER", "SITES", "UPLIFT"),
                        help="a model: column label, folder of tgsNNNNNN files, gauge numbers (original, corrected, "
                             "both, or a list such as DART=5,Talengen=1+101,Davao=2+102,Bitung=3) and the vertical "
                             "motion of the instruments (a source of the uplift table, a folder holding "
                             "disp.SD01.000.grd to disp.SD06.000.grd, or none)")
    parser.add_argument("--archive", action="store_true", help="read the run folders inside jagurs.zip")
    parser.add_argument("--constants", default=HERE / "tide_constants.csv", help="tide constants of the radar records")
    parser.add_argument("--uplift-table", default=HERE / "instrument_uplift.csv",
                        help="vertical motion of the instruments for the named sources")
    parser.add_argument("--dart-delay", type=float, default=DART_DELAY, help="delay of the DART model, minutes")
    parser.add_argument("--csv", help="write every value, with full precision, to this file")
    args = parser.parse_args()

    if args.archive:
        with zipfile.ZipFile(HERE / "jagurs.zip") as archive:
            compare_runs(args, zipfile.Path(archive))
    else:
        compare_runs(args, Path())


def compare_runs(args, root):
    check_offsets()
    constants = read_constants(args.constants)
    folder = Path(args.records)
    records = {s: coastal_record(folder / "tidegauges", *SENSORS[s], constants[SENSORS[s]]) for s in SENSORS}
    records["DART"] = dart_record(folder / "dart" / "52405_2026.txt")
    for station, record in records.items():
        marks = record.index.to_numpy() - np.floor(record.index.to_numpy())
        if not np.allclose(marks, .3, atol=1e-6):
            raise SystemExit(f"The {station} record does not fall on the instrument minute marks.")
    table = read_uplift_table(args.uplift_table)

    results = {}   # (station, site label) -> {column: {(feature, horizon): (value, time)}}
    offsets = []
    # Runs that share a label (two gauge folders of one calculation) fill one column.
    columns = ["Observed"] + list(dict.fromkeys(label for label, *_ in args.run))
    for station in STATIONS:
        for horizon in (180, 240):
            found = features(station, observed(records[station], horizon), minutes(horizon), horizon)
            results.setdefault((station, None), {}).setdefault("Observed", {}).update(
                {(name, horizon): v for name, v in found.items()})
    for label, run_folder, sites_spec, uplift_spec in args.run:
        sites = parse_sites(sites_spec)
        up = instrument_uplift(uplift_spec, table)
        for station in STATIONS:
            for number in sites.get(station, []):
                path = root / run_folder / f"tgs{number:06d}"
                if not path.is_file():
                    print(f"{label}: no gauge file {path.name} for {station}", file=sys.stderr)
                    continue
                seconds, eta, depth, grid = read_tgs(path)
                if depth <= 0:
                    print(f"{label}: gauge {number} ({station}) lies on land in the model", file=sys.stderr)
                    continue
                if np.min(depth + eta) < 0.001:
                    print(f"{label}: gauge {number} ({station}) may dry during the run", file=sys.stderr)
                t_native = np.r_[0, seconds / 60]
                z_native = np.r_[0, eta]
                key = (station, site_label(station, depth))
                for horizon in (180, 240):
                    if t_native[-1] + 1e-6 < horizon:
                        print(f"{label}: gauge {number} ends before {horizon} min", file=sys.stderr)
                        continue
                    dense = np.arange(horizon * 10 + 1) / 10.
                    curve = matched(station, dense, np.interp(dense, t_native, z_native), up[station], horizon,
                                    records[station], args.dart_delay)
                    t = minutes(horizon)
                    found = features(station, curve, t, horizon)
                    results.setdefault(key, {}).setdefault(label, {}).update(
                        {(name, horizon): v for name, v in found.items()})
                    if horizon == 180 and not any(o[:2] == (label, key[1]) for o in offsets):
                        lo, hi = OFFSET_WINDOWS[station]
                        lag, r_best, r_zero, n = best_offset(observed(records[station], horizon), curve, t, lo, hi)
                        offsets.append((label, key[1], number, lo, hi, lag, r_best, r_zero, n))

    def cell(station, values, feature, horizon):
        if values is None:
            return "unrecorded"
        value, at = values.get((feature, horizon), (np.nan, np.nan))
        if not np.isfinite(value):
            return "unresolved"
        scale = 100 if station == "DART" else 1
        text = f"{scale * value:+.3f}"
        return text if feature.startswith("at observed") else f"{text} ({at:.1f})"

    lines, flat = [], []
    head = ["Station and model depth", "Feature"] + columns
    for station, feature, horizon, name in ROWS:
        unit = "cm" if station == "DART" else "m"
        keys = sorted((k for k in results if k[0] == station and k[1] is not None),
                      key=lambda k: -float(k[1].split(", ")[1][:-2]) if ", " in k[1] else 0)
        for key in keys or [(station, station)]:
            row = [key[1], f"{name} ({unit})", cell(station, results[(station, None)]["Observed"], feature, horizon)]
            for label in columns[1:]:
                row.append(cell(station, results.get(key, {}).get(label), feature, horizon))
                v = results.get(key, {}).get(label, {}).get((feature, horizon))
                if v:
                    flat.append(dict(column=label, site=key[1], feature=feature, horizon_min=horizon,
                                     value_m=v[0], time_min=v[1]))
            lines.append(row)
    for station, feature, horizon, name in ROWS:
        v = results[(station, None)]["Observed"].get((feature, horizon))
        if v:
            flat.append(dict(column="Observed", site=station, feature=feature, horizon_min=horizon,
                             value_m=v[0], time_min=v[1]))
    widths = [max(len(str(r[i])) for r in [head] + lines) for i in range(len(head))]
    print("Each entry gives signed height (DART in cm, others in m) and, in brackets, minutes after the origin.")
    print("  ".join(h.ljust(w) for h, w in zip(head, widths)).rstrip())
    for r in lines:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip())
    if offsets:
        print("\nBest time offset over -15 to +15 min (a positive offset delays the model), three-hour filters.")
        head = ["Model", "Station and model depth", "Gauge", "Window (min)", "Offset (min)", "r at offset",
                "r at zero"]
        rows = [[a, b, str(c), f"{d}-{e}", "n/a" if not np.isfinite(f) else f"{f:+d}", f"{g:.2f}", f"{h:.2f}"]
                for a, b, c, d, e, f, g, h, _ in offsets]
        widths = [max(len(r[i]) for r in [head] + rows) for i in range(len(head))]
        print("  ".join(h.ljust(w) for h, w in zip(head, widths)).rstrip())
        for r in rows:
            print("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip())
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["column", "site", "feature", "horizon_min", "value_m", "time_min"])
            writer.writeheader()
            writer.writerows(flat)


if __name__ == "__main__":
    main()
