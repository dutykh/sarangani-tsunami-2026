# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Compare early pressure and radar excursions with independent USGS phase picks."""

from pathlib import Path
import sys
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))
from records import ROOT, RES, CLEAN, ORIGIN, CORE
import pandas as pd
import numpy as np

r = ET.parse(ROOT / "data/usgs/phases.xml")
lookup = {p.attrib["publicID"]: p for p in r.findall(".//{*}pick")}
rows = []
for a in r.findall(".//{*}arrival"):
    p = lookup.get(a.findtext("{*}pickID"))
    dist = a.findtext("{*}distance")
    phase = a.findtext("{*}phase", "")
    if p is not None and dist and phase.startswith("P"):
        when = pd.Timestamp(p.findtext("{*}time/{*}value")).tz_convert(None)
        rows.append(
            (
                float(dist),
                p.find("{*}waveformID").get("stationCode"),
                phase,
                (when - ORIGIN).total_seconds() / 60,
            )
        )
picks = (
    pd.DataFrame(rows, columns=["degrees", "seismometer", "phase", "minute"])
    .drop_duplicates()
    .sort_values("degrees")
)
picks.to_csv(RES / "usgs_picks.csv", index=False)
st = pd.read_csv(RES / "stations.csv").set_index("code")
out = []
for p in sorted(CLEAN.glob("*.csv.gz")):
    key = p.name.split(".")[0]
    c, s = key.rsplit("_", 1)
    if c not in CORE:
        continue
    km = st.loc[c, "distance_km"]
    sec = np.interp(km / 111.195, picks.degrees, picks.minute)
    a = max(0, sec - 0.5)
    b = km / (2.5 * 60) + 1
    d = pd.read_csv(p)
    delta = d.raw_m.diff() - d.tide_m.diff()
    bg = delta[(d.minute < 0) & (d.minute >= -6 * 1440)].abs().dropna()
    w = (d.minute >= a) & (d.minute <= b) & delta.notna()
    v = delta[w].abs()
    out.append(
        dict(
            code=c,
            sensor=s,
            P_reference_min=sec,
            interval_start_min=a,
            interval_end_min=b,
            n_differences=len(v),
            max_abs_increment_m=v.max(),
            minute_at_max=d.minute[v.idxmax()] if len(v) else np.nan,
            bg_p99_abs_increment_m=bg.quantile(0.99),
            background_fraction_ge=np.mean(bg >= v.max()) if len(v) else np.nan,
        )
    )
pd.DataFrame(out).to_csv(RES / "seismic_clock_check.csv", index=False, float_format="%.5g")
