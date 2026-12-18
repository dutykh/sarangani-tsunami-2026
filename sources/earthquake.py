# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Read the independent earthquake solutions and count the USGS aftershocks."""
import csv
from datetime import datetime, timezone
import json
from math import log10
from pathlib import Path

HERE = Path(__file__).resolve().parent
UTC = timezone.utc
ORIGIN = datetime(2026, 6, 7, 23, 37, 42, tzinfo=UTC)


def solutions():
    usgs = json.loads((HERE / "catalogue" / "us7000srb1.json").read_text())
    when = datetime.fromtimestamp(usgs["time"]/1000, UTC)
    lon, lat, z = usgs["geometry"]["coordinates"]
    print(f"USGS hypocentre at {lat}° N, {lon}° E and {z} km, origin {when.isoformat()}")
    for tensor in usgs["moment-tensor"]:
        p = tensor["properties"]
        t = datetime.fromisoformat(p["derived-eventtime"].replace("Z", "+00:00"))
        duration = p.get("sourcetime-duration")
        yield ["USGS", p["derived-magnitude-type"], p["derived-latitude"], p["derived-longitude"],
               p["derived-depth"], (t-ORIGIN).total_seconds(), float(duration)/2 if duration else "",
               p["scalar-moment"], p["derived-magnitude"],
               *(p[f"nodal-plane-{n}-{v}"] for n in (1, 2) for v in ("strike", "dip", "rake"))]
    ndk = (HERE / "catalogue" / "C202606072337A.ndk").read_text().splitlines()
    # NDK gives the scalar moment in units of ten to the exponent in dyne cm.
    loc, axes = ndk[2].split(), ndk[4].split()
    moment = float(axes[-7]) * 10**(int(ndk[3].split()[0])-7)
    yield ["Global CMT", ndk[1].split()[0], loc[3], loc[5], loc[7], loc[1],
           ndk[1].split()[-1], moment, f"{(log10(moment)-9.1)/1.5:.2f}", *axes[-6:]]


def main():
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    with (out / "earthquake_solutions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["catalogue", "solution", "lat_deg", "lon_deg", "depth_km", "time_s",
                    "half_duration_s", "M0_Nm", "Mw", "strike1_deg", "dip1_deg", "rake1_deg",
                    "strike2_deg", "dip2_deg", "rake2_deg"])
        for row in solutions():
            w.writerow(row)
            print(*row)
    with (HERE.parent / "observations" / "data" / "aftershocks.csv").open() as f:
        events = list(csv.DictReader(f))
    assert len({r["id"] for r in events}) == len(events)
    lat, lon, z = [[float(r[k]) for r in events] for k in ("latitude", "longitude", "depth_km")]
    print(f"USGS aftershocks, {len(events)} events, {min(lat)} to {max(lat)}° N, "
          f"{min(lon)} to {max(lon)}° E, {z.count(35.)} depths exactly 35 km")
    print("North to south at 5.4 and 5.0° N", sum(t > 5.4 for t in lat),
          sum(5 <= t <= 5.4 for t in lat), sum(t < 5 for t in lat))
    print("Inside the 4.6 to 5.8° N, 125.0 to 125.5° E rectangle",
          sum(4.6 <= a <= 5.8 and 125 <= b <= 125.5 for a, b in zip(lat, lon)))
    for r in events:
        if float(r["mag"]) >= 6.:
            t = datetime.fromisoformat(r["time"].replace("Z", "+00:00"))
            print(f"{r['id']} {(t-ORIGIN).total_seconds()/60:.3f} min, {r['magType']} {r['mag']}, "
                  f"{r['latitude']}° N, {r['longitude']}° E, {r['depth_km']} km")


if __name__ == "__main__":
    main()
