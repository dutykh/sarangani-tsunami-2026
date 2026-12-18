# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Apply the instrument filters and reduce JAGURS records to the curves of the paper."""
import argparse
import csv
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

import compare_features as cf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
EARLY = ("USGS_v1", "KK_USGSGRID", "KK_BEST", "KK_S4")
JOINT = ("double", "long", "long_north")
V2 = "USGS_v2"
LABELS = {
    "Observed": "observed", "USGS v1": "USGS_v1", "KK on USGS plane": "KK_USGSGRID",
    "KK best plane": "KK_BEST", "KK all data": "KK_S4", "KK USGS": "KK_USGSGRID",
    "Two faults": "double", "AR plane": "long", "AR north": "long_north", "USGS v2": V2,
}
GAUGES = {"DART": 5, "Talengen": 1, "Davao": 2, "Bitung": 3}


def observations():
    constants = cf.read_constants(HERE / "tide_constants.csv")
    obs = HERE / "records"
    records = {s: cf.coastal_record(obs / "tidegauges", *ch, constants[ch])
               for s, ch in cf.SENSORS.items()}
    records["DART"] = cf.dart_record(obs / "dart" / "52405_2026.txt")
    return records


def long_records():
    """The earlier figure uses the longer coastal series, including three hours of pre-event data."""
    folder = ROOT.parent / "observations" / "data" / "sea_level"
    table = pd.read_csv(folder / "coastal_gauges.csv")
    output = {}
    sensors = {**cf.SENSORS, "Kema": ("KMMSI", "rad"), "Malakal": ("mala", "ra3")}
    for s, (_, channel) in sensors.items():
        rows = table[(table.station == s) & (table.sensor == channel)]
        df = rows.set_index("minutes").rename(columns={"detided_m": "residual_m"})
        df["measured"] = df.status == "measured"
        output[s] = df
    return output


def gauge_path(folder, model, gid):
    return folder / model / f"tgs{gid:06d}"


def filtered(station, native, up, horizon, record, decimal=False):
    sec, z, depth, grid = native
    if depth <= 0 or sec[-1] < 60*horizon or not np.isfinite(z).all():
        raise ValueError(f"Dry, incomplete or invalid series at {station} on grid {grid}")
    times = sec/60.
    if decimal:
        # The earlier waveform data were tabulated to eight decimal minutes and twelve
        # significant digits in elevation before resampling. Retain this precision here.
        times = np.round(times, 8)
        z = np.array([float(f"{v:.12g}") for v in z])
    dense = np.arange(10*horizon + 1)/10.
    height = np.interp(dense, np.r_[0, times], np.r_[0, z])
    return cf.matched(station, dense, height, up, horizon, record, cf.DART_DELAY)


def check_features(waves):
    """Compare the full precision heights and times with the independent tabulations."""
    for file in ("features_four_sources", "features_final", "features_usgs_v2"):
        errors = []
        with (HERE / f"{file}.csv").open() as table:
            for r in csv.DictReader(table):
                model = LABELS[r["column"]]
                site = r["site"]
                s = site.split(",")[0]
                if model != "observed":
                    if site.endswith("6.35 m"):
                        s = "Harbour"
                    elif site.endswith("34.93 m"):
                        s = "Proxy"
                h = int(r["horizon_min"])
                curve = waves[f"{model}_{s}_{h}"]
                val, at = cf.features(site.split(",")[0], curve, cf.minutes(h), h)[r["feature"]]
                if not np.isfinite(val) or abs(at - float(r["time_min"])) > 1.e-7:
                    raise ValueError(f"{file} differs at {r}")
                errors.append(abs(val - float(r["value_m"])))
        print(f"{file}, {len(errors)} pairs, maximum height error {max(errors):.3g} m")
        if max(errors) > 2.e-10:
            raise ValueError(f"Different heights in {file}")


def reduce(folder, check):
    cf.check_offsets()
    records = observations()
    extended = {**long_records(), "DART": records["DART"]}
    waves, early = {}, {}
    for s, record in records.items():
        for h in (180, 240):
            values = cf.observed(record, h)
            waves[f"observed_{s}_{h}"] = values
            if h == (240 if s == "Davao" else 180):
                early[f"observed_{s}"] = np.round(cf.observed(extended[s], h), 5)

    for model in (*EARLY, V2, *JOINT):
        loc = ROOT / "final" / model if model in JOINT else ROOT / "early" / model
        vertical = loc / "vertical" if model in JOINT else loc
        up = cf.uplift_from_grids(vertical / "disp.multrupt")
        # The plotted four-hour traces use the forcing grid, whereas the table
        # subtracts the purely vertical motion of the instrument.
        plotted = cf.uplift_from_grids(loc / "combined" / "disp.multrupt") if model in JOINT else up
        for s, gid in GAUGES.items():
            native = cf.read_tgs(gauge_path(folder, model, gid))
            for h in (180, 240):
                waves[f"{model}_{s}_{h}"] = filtered(s, native, up[s], h, records[s])
            if model in EARLY:
                h = 240 if s == "Davao" else 180
                early[f"{model}_{s}"] = filtered(s, native, up[s], h, extended[s], True)
            if model in ("double", "long"):
                waves[f"{model}_{s}_plot"] = filtered(s, native, plotted[s], 240, records[s])
        if model not in ("USGS_v1", "KK_USGSGRID"):
            for s, loc, gid in (("Talengen", "Harbour", 101), ("Davao", "Proxy", 102)):
                number = gid + (2000 if model == "KK_S4" else 0)
                native = cf.read_tgs(gauge_path(folder, model, number))
                for h in (180, 240):
                    waves[f"{model}_{loc}_{h}"] = filtered(s, native, up[s], h, records[s])

    if check:
        check_features(waves)
    RESULTS.mkdir(exist_ok=True)
    np.savez_compressed(RESULTS / "matched.npz", **waves)
    np.savez_compressed(RESULTS / "early_curves.npz", **early)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Read case directories here instead of jagurs.zip")
    args = parser.parse_args()
    if args.runs is None:
        with zipfile.ZipFile(HERE / "jagurs.zip") as runs:
            reduce(zipfile.Path(runs), True)
    else:
        reduce(args.runs, False)


if __name__ == "__main__":
    main()
