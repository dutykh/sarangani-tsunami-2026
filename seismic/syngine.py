# Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Retrieve Syngine displacement Green's functions in resumable batches."""
import argparse
from time import perf_counter

import numpy as np
from obspy import read_inventory
from obspy.clients.syngine import Client
from scipy.signal import butter, sosfiltfilt

from download_regional import ORIGIN, OUT
from files import MODELS, NS, NTR, N_NORTH, REG, records
from operators import RAKES, SOURCES

MODEL, MOMENT = "ak135f_5s", 1e19


def stations():
    names = np.load(REG / "obs_regional.npz")["stations"]
    bulk = []
    for name in names:
        net, sta = name.split(".")
        sensor = read_inventory(str(REG / "resp" / f"{name}.xml"))[0][0]
        bulk.append(dict(networkcode=net, stationcode=sta,
                         latitude=sensor.latitude, longitude=sensor.longitude))
    return names, bulk


def query(fault, rake, bulk):
    return dict(model=MODEL, bulk=bulk, sourcelatitude=float(fault["lat"]),
                sourcelongitude=float(fault["lon"]),
                sourcedepthinmeters=max(float(fault["depth_sl_km"]), 1.) * 1000,
                origintime=ORIGIN, starttime=ORIGIN, endtime=ORIGIN + NTR, dt=1.,
                sourcedoublecouple=[float(fault["strike"]), float(fault["dip"]), rake, MOMENT],
                units="displacement", components="ZNE")


def sample(stream, names):
    g = np.zeros((len(names), 3, NTR))
    for k, name in enumerate(names):
        net, sta = name.split(".")
        for q, cmp in enumerate("ZNE"):
            tr, = stream.select(network=net, station=sta, component=cmp)
            vals = tr.data[:NTR]
            if not len(vals) or not np.isfinite(vals).all():
                raise ValueError(f"Invalid synthetic at {name} {cmp}")
            g[k, q, :len(vals)] = vals
    return g


def reduce(g):
    # Low pass at 0.1 Hz before decimating from 1 s to 2 s.
    sos = butter(6, .1, fs=1., output="sos")
    return sosfiltfilt(sos, g, axis=-1)[..., ::2].astype(np.float32)


def main():
    start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=NS)
    parser.add_argument("--plan", action="store_true", help="Build the requests offline")
    args = parser.parse_args()
    if not 1 <= args.first <= args.last <= NS:
        parser.error(f"Select subfaults between 1 and {NS}")
    names, bulk = stations()
    faults = records(MODELS / "subfaults_long_plane.csv")
    cache = OUT / "syngine"
    if not args.plan:
        cache.mkdir(parents=True, exist_ok=True)
        client = Client(timeout=90)
    for number in range(args.first, args.last+1):
        for rake in RAKES:
            request = query(faults[number-1], rake, bulk)
            path = cache / f"patch_{number:03d}_{int(rake)}.npy"
            if args.plan or path.exists():
                continue
            stream = client.get_waveforms_bulk(**request)
            g = sample(stream, names)
            np.save(path, g)
            print(f"Subfault {number}, rake {rake:g}°, elapsed {perf_counter()-start:.1f} s", flush=True)
    print(f"{args.last-args.first+1} subfaults, {len(RAKES)} rakes, {len(bulk)} stations")
    if args.plan:
        return
    for name, lo, hi, tag in ((SOURCES[0], 1, N_NORTH, "joint_best"),
                              (SOURCES[1], N_NORTH+1, NS, "joint_best_south")):
        paths = [cache / f"patch_{i:03d}_{int(r)}.npy" for i in range(lo, hi+1) for r in RAKES]
        if not all(f.exists() for f in paths):
            continue
        g2 = np.array([reduce(np.load(f)) for f in paths]).reshape(-1, 2, len(names), 3, NTR//2)
        np.savez_compressed(OUT / name, G2=g2, stations=names, t=np.arange(NTR, dtype=float),
                            M0=MOMENT, model=MODEL, jdir=tag)
        print("Wrote", name)


if __name__ == "__main__":
    main()
