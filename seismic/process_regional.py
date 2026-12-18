# Dr. Amin Rashidi (Institute of Geophysics, University of Tehran, Tehran, Iran)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Convert the regional miniSEED records to displacement in the 40 to 167 s band."""
import argparse
from pathlib import Path

import numpy as np
from obspy import Stream, UTCDateTime, read, read_inventory
from obspy.geodetics import gps2dist_azimuth, locations2degrees
from obspy.taup import TauPyModel

from files import NTR, REG, WORK

T0 = UTCDateTime("2026-06-07T23:37:41")
HYP = (5.599, 125.056, 55.2)
FMIN, FMAX = 0.006, 0.025


def process(folder):
    names = np.load(REG / "obs_regional.npz")["stations"]
    inv = read_inventory(str(folder / "resp" / "*.xml"))
    taup = TauPyModel("ak135")
    d = np.zeros((len(names), 3, NTR))
    w0, w1, dist, azs = np.zeros((4, len(names)))
    for k, nm in enumerate(names):
        if nm == "IU.DAV":
            # The broadband sensor clipped during the main shock.
            st = read(str(folder / "raw" / "IU.DAV.strongmotion.mseed")).select(channel="LN?")
        else:
            st = Stream()
            for path in sorted((folder / "raw").glob(f"{nm}.*.mseed")):
                st += read(str(path))
            loc = min(tr.stats.location for tr in st)
            st = st.select(location=loc, channel="BH?")
        st.merge(fill_value="interpolate")
        st.detrend("demean")
        st.taper(0.05)
        st.remove_response(inventory=inv, output="DISP", pre_filt=(FMIN / 2, FMIN, FMAX * 2, FMAX * 4))
        st.rotate("->ZNE", inventory=inv)
        st.filter("bandpass", freqmin=FMIN, freqmax=FMAX, corners=4, zerophase=True)
        st.interpolate(1.0, starttime=T0, npts=NTR)
        for q, c in enumerate("ZNE"):
            d[k, q] = st.select(component=c)[0].data
        co = inv.get_coordinates(st[0].id, T0)
        endpoints = (*HYP[:2], co["latitude"], co["longitude"])
        dd, az, _ = gps2dist_azimuth(*endpoints)
        tp = taup.get_travel_times(HYP[2], locations2degrees(*endpoints), ["P", "p", "Pn"])[0].time
        dist[k], azs[k] = dd / 1000, az
        w0[k], w1[k] = max(tp - 20, 0), min(dd / 2800 + 150, NTR - 1)
        print(f"{nm:9s} {dd/1e3:6.0f} km  azimuth {az:4.0f}  window {w0[k]:5.0f} to {w1[k]:5.0f} s")
    WORK.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(WORK / "obs_regional.npz", d=d, stations=names, win0=w0, win1=w1,
                        dist_km=dist, az=azs, fmin=FMIN, fmax=FMAX)
    with np.load(REG / "obs_regional.npz") as old:
        print("Maximum difference in displacement (m)", np.abs(d - old["d"]).max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=REG, help="Folder containing raw and resp")
    process(parser.parse_args().input)

