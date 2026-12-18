# Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Fetch the archived regional station set from EarthScope and GEOFON."""
import argparse

import numpy as np
from obspy import UTCDateTime
from obspy.clients.fdsn import Client

from files import REG, WORK

ORIGIN = UTCDateTime("2026-06-07T23:37:41")
BEG, END = ORIGIN - 300, ORIGIN + 1500
OUT = WORK / "download"


def fetch(client, station, strong):
    net, sta = station.split(".")
    channel = "HN?,LN?" if strong else "BH?,HH?"
    inv = client.get_stations(network=net, station=sta, channel=channel, starttime=BEG,
                              endtime=END, level="response")
    stream = client.get_waveforms(net, sta, "*", channel, BEG, END)
    suffix = ".HN" if strong else ""
    inv.write(str(OUT / "resp" / f"{station}{suffix}.xml"), format="STATIONXML")
    if strong:
        stream.write(str(OUT / "raw" / f"{station}.strongmotion.mseed"), format="MSEED")
    else:
        for name in sorted({trace.id for trace in stream}):
            stream.select(id=name).write(str(OUT / "raw" / f"{name}.mseed"), format="MSEED")
    print(f"{station} {channel}, {len(stream)} records")


def main():
    stations = list(np.load(REG / "obs_regional.npz")["stations"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stations", nargs="+", choices=stations, default=stations)
    parser.add_argument("--plan", action="store_true", help="List the queries without contacting the services")
    args = parser.parse_args()
    clients = {}
    for station in args.stations:
        service = "GFZ" if station.startswith("GE.") else "EARTHSCOPE"
        print(service, station, BEG, END, "BH?,HH?", "HN?,LN?" if station == "IU.DAV" else "")
        if args.plan:
            continue
        for sub in ("raw", "resp"):
            (OUT / sub).mkdir(parents=True, exist_ok=True)
        if service not in clients:
            clients[service] = Client(service, timeout=60)
        fetch(clients[service], station, False)
        if station == "IU.DAV":
            fetch(clients[service], station, True)


if __name__ == "__main__":
    main()
