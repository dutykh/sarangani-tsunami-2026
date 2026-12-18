# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Compare outward and backward travel times for point sources and uplift sets on the regional grid."""

from pathlib import Path
from itertools import combinations
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARR, TAB, interp, np, rows, uplift, writecsv
from travel_times import primary
from locate import PICKS


def station_times(x, y, sites):
    """Sample the two independent station fields of each unordered pair at the opposite wet cells."""
    field = {}
    index = {}
    for site in sites:
        key = site["key"]
        field[key] = np.load(ARR / "station_seconds" / (key + ".npy"), mmap_mode="r")
        index[key] = (
            np.argmin(abs(y - float(site["wet_lat"]))),
            np.argmin(abs(x - float(site["wet_lon"]))),
        )
        if field[key][index[key]] != 0:
            raise ValueError(f"Wrong source cell for {key}")
    pairs = []
    for a, b in combinations(field, 2):
        ab = int(field[a][index[b]])
        ba = int(field[b][index[a]])
        if max(ab, ba) == 65535:
            raise ValueError(f"Disconnected pair {a}, {b}")
        pairs.append(
            dict(
                station_a=a,
                station_b=b,
                both_in_fit=a in PICKS and b in PICKS,
                a_to_b_s=ab,
                b_to_a_s=ba,
                absolute_difference_s=abs(ab - ba),
            )
        )
    writecsv(TAB / "station_reciprocity.csv", pairs)
    print(
        "Maximum station-to-station difference in seconds",
        max(p["absolute_difference_s"] for p in pairs),
    )


def main():
    x, y, h = primary()
    sdefs = rows(TAB / "source_definitions.csv")
    sites = rows(TAB / "stations_regional.csv")
    station_times(x, y, sites)
    independent = {
        (r["source"], r["station"]): float(r["minutes"])
        for r in rows(TAB / "forward_minutes.csv")
        if r["minutes"]
    }
    specs = {}
    data = []
    rx = (x >= 124) & (x <= 126.5)
    ry = (y >= 4.2) & (y <= 6.7)
    iy = np.flatnonzero(ry)
    ix = np.flatnonzero(rx)
    for r in sdefs:
        key = r["source"]
        if "_p" in key:
            case = key.rsplit("_p", 1)[0]
            d = uplift(case)
            u = interp(d, x[rx][None, :], y[ry][:, None])
            ok = (h[np.ix_(ry, rx)] > 0) & (u >= float(r["threshold_m"]) - 5e-7)
            jj, ii = np.nonzero(ok)
            specs[key] = (iy[jj], ix[ii])
        else:
            specs[key] = (
                np.array([int(np.argmin(abs(y - float(r["lat"]))))]),
                np.array([int(np.argmin(abs(x - float(r["lon"]))))]),
            )
    for s in sites:
        times = np.load(ARR / "station_seconds" / (s["key"] + ".npy"), mmap_mode="r")
        for source, (jj, ii) in specs.items():
            vals = times[jj, ii]
            finite = vals[vals < 65535]
            rev = finite.min() / 60 if len(finite) else np.nan
            fwd = independent.get((source, s["key"]), np.nan)
            data.append(
                dict(
                    source=source,
                    station=s["key"],
                    forward_minutes=fwd,
                    station_to_source_minutes=rev,
                    forward_minus_reverse_min=fwd - rev,
                    preferred_minutes=fwd if np.isfinite(fwd) else rev,
                )
            )
    writecsv(TAB / "all_source_station_times.csv", data)
    v = [
        abs(r["forward_minus_reverse_min"])
        for r in data
        if np.isfinite(r["forward_minutes"]) and "_p" not in r["source"]
    ]
    print("Point-source reciprocity absolute minutes, median/p90/max", np.percentile(v, [50, 90, 100]))


if __name__ == "__main__":
    main()
