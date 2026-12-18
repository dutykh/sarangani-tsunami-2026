# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Download all IOC channels. Cache complete validated replies and retry missing windows."""

import csv
import gzip
import json
import math
import re
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
API = "https://www.ioc-sealevelmonitoring.org/service.php?"
CORE = "TBSSI KMMSI MRTMI AMTSI BETSI bitu davo mala kame imek pele".split()


def download(url):
    request = Request(
        url,
        headers={
            "User-Agent": "Sarangani research, sea level records",
            "Accept-Encoding": "gzip",
        },
    )
    with urlopen(request, timeout=120) as response:
        body = response.read()
        return gzip.decompress(body) if response.headers.get("Content-Encoding") == "gzip" else body


def distance(station):
    lat, lon = station["Lat"], station["Lon"]
    if lat is None or lon is None:
        return math.inf
    rad = math.radians
    h = (
        math.sin(rad(lat - 5.5994) / 2) ** 2
        + math.cos(rad(lat)) * math.cos(rad(5.5994)) * math.sin(rad(lon - 125.056) / 2) ** 2
    )
    return 12742 * math.asin(math.sqrt(h))


def catalogue(body):
    keys = ["Code", "Location", "countryname", "Lat", "Lon", "status"]
    return [{k: s[k] for k in keys} for s in json.loads(body)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path(os.environ.get("OBS_WORK", ROOT / "work")) / "download"
    )
    parser.add_argument(
        "--offline", action="store_true", help="read the recorded IOC replies and check the inventory"
    )
    parser.add_argument(
        "--test", action="store_true", help="one day at Davao, using the recorded station list"
    )
    parser.add_argument("codes", nargs="*")
    args = parser.parse_args()
    work = Path(os.environ.get("OBS_WORK", ROOT / "work"))
    work.mkdir(exist_ok=True, parents=True)
    DIR = (ROOT / "data" if args.offline else args.out) / "ioc"
    DIR.mkdir(parents=True, exist_ok=True)
    catalog = (ROOT / "data/ioc" if args.test else DIR) / "stations.json"
    if not catalog.exists():
        if args.offline or args.test:
            raise FileNotFoundError(catalog)
        content = download(API + "query=stationlist&showall=a&format=json")
        catalog.write_text(json.dumps(catalogue(content), ensure_ascii=False) + "\n")
    nearby = {s["Code"]: s for s in json.loads(catalog.read_bytes()) if distance(s) <= 3000}
    with ((work if args.offline else args.out) / "stations.csv").open("w") as stream:
        w = csv.writer(stream)
        w.writerow(
            [
                "code",
                "name",
                "country",
                "latitude",
                "longitude",
                "distance_km",
                "ioc_status",
            ]
        )
        for code, s in sorted(nearby.items(), key=lambda row: distance(row[1])):
            w.writerow(
                [
                    code,
                    s["Location"],
                    s["countryname"],
                    s["Lat"],
                    s["Lon"],
                    round(distance(s), 2),
                    s["status"],
                ]
            )
    plan = []
    for a, b in [(7, 10), (4, 7), (1, 4), (10, 13)]:
        plan.extend((c, a, b) for c in CORE)
    for a, b in [(13, 16), (16, 19), (19, 21)]:
        plan.extend((c, a, b) for c in ("davo", "TBSSI"))
    plan.extend((c, 5, 9) for c in sorted(nearby, key=lambda k: distance(nearby[k])) if c not in CORE)
    if args.codes:
        plan = [p for p in plan if p[0] in args.codes]
    if args.test:
        plan = [("davo", 7, 8)]
    if not plan:
        raise SystemExit("Unknown station")

    def fetch(window):
        code, a, b = window
        if not re.fullmatch(r"[\w-]+", code):
            raise ValueError(code)
        output = DIR / f"{code}_{a:02d}_{b:02d}.json.gz"
        if output.exists():
            return
        if args.offline:
            raise FileNotFoundError(output)
        params = dict(
            query="data",
            code=code,
            timestart=f"2026-06-{a:02d}",
            timestop=f"2026-06-{b:02d}",
            format="json",
        )
        url = API + urlencode(params)
        for attempt in range(3):
            try:
                content = download(url)
                rows = json.loads(content)
                if not isinstance(rows, list) or (rows and "stime" not in rows[0]):
                    if isinstance(rows, dict) and "no data" in str(rows).lower():
                        rows = []
                    else:
                        raise ValueError(str(rows)[:180])
                tmp = output.with_suffix(".part")
                tmp.write_bytes(gzip.compress(content, compresslevel=4, mtime=0))
                tmp.replace(output)
                print(code, a, b, len(rows), flush=True)
                break
            except Exception as error:
                print("request failure", code, a, b, str(error)[:160], flush=True)
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch, plan))


if __name__ == "__main__":
    main()
