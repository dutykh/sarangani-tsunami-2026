# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Retrieve NOAA pressure and coastal data, tidal turning points and agency measurements."""

from pathlib import Path
from urllib.request import urlopen, Request
import argparse
import os
import re
import csv

ROOT = Path(__file__).resolve().parents[1]
urls = {
    "ndbc/june.txt": "https://www.ndbc.noaa.gov/dart_data.php?station=52405&startmonth=6&startday=1&startyear=2026&endmonth=7&endday=1&endyear=2026",
    "ndbc/52405t2026.nc": "https://dods.ndbc.noaa.gov/thredds/fileServer/data/dart/52405/52405t2026.nc",
    "ncei/event6173.json": "https://www.ngdc.noaa.gov/hazel/hazard-service/api/v1/tsunamis/runups?tsunamiEventId=6173",
    "bmkg/bulletin3.html": "https://rtsp.bmkg.go.id/publicdetail.php?eventid=20260608005300",
    "bmkg/bulletin4.html": "https://rtsp.bmkg.go.id/publicdetail.php?eventid=20260608014900",
    "noaa/pago_minute.json": "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=one_minute_water_level&begin_date=20260605&end_date=20260609&datum=MSL&station=1631428&time_zone=gmt&units=metric&format=json",
    "noaa/ptwc5.txt": "https://www.tsunami.gov/events/PHEB/2026/06/07/26158002/5/WEPA40/WEPA40.txt",
    "noaa/ptwc6.txt": "https://www.tsunami.gov/events/PHEB/2026/06/07/26158002/6/WEPA40/WEPA40.txt",
    "tides/general-santos.html": "https://tideplanet.com/philippines/soccsksargen/general-santos/tides/2026/",
    "tides/maasim.html": "https://tideplanet.com/philippines/soccsksargen/maasim/tides/2026/",
    "tides/kiamba.html": "https://tideplanet.com/philippines/soccsksargen/kiamba/tides/2026/",
    "tides/jose-abad-santos.html": "https://tideplanet.com/philippines/davao/jose-abad-santos/tides/2026/",
    "tides/glan.html": "https://tideplanet.com/philippines/soccsksargen/glan/tides/2026/",
    "tides/sarangani.html": "https://tideplanet.com/philippines/davao/sarangani/tides/2026/",
    "tides/bitung.html": "https://tideplanet.com/indonesia/north-sulawesi/bitung/tides/2026/",
    "tides/davao.html": "https://tideplanet.com/philippines/davao/davao-city/tides/2026/",
    "tides/malakal.html": "https://tideplanet.com/palau/palau/koror/tides/2026/",
    "usgs/phases.xml": "https://earthquake.usgs.gov/product/phase-data/us7000srb1/us/1786814819040/quakeml.xml",
}
for idnum in (21420, 56003):
    urls[f"ndbc/{idnum}.txt"] = (
        f"https://www.ndbc.noaa.gov/dart_data.php?station={idnum}&startmonth=6&startday=1&startyear=2026&endmonth=6&endday=12&endyear=2026"
    )
for number in (2, 3, 4):
    urls[f"noaa/ptwc{number}.txt"] = (
        f"https://www.tsunami.gov/events/PHEB/2026/06/07/26158002/{number}/WEPA40/WEPA40.txt"
    )


def reduce(raw, dest):
    """Extract only measurements from pages. Tide times are local to the named station."""
    from lxml import html
    import pandas as pd

    dest.mkdir(exist_ok=True, parents=True)
    tides = []
    for src in sorted((raw / "tides").glob("*.html")):
        doc = html.fromstring(src.read_bytes())
        desc = doc.xpath('//p[contains(@class,"muted")]')[0].text_content()
        datum = "MSL" if "mean sea level" in desc else "MLLW"
        method = "FES2022 extrema" if "FES2022" in desc else "published station extrema"
        for row in doc.xpath('//*[@id="mes-6"]//tr[@id]'):
            for td in row.xpath('./td[contains(@class,"x")]'):
                hs = td.xpath(".//@data-hm")
                v = td.xpath(".//@data-m")
                if hs and v:
                    local = pd.Timestamp(row.get("id")[2:] + " " + hs[0])
                    tides.append(
                        (src.stem, local, float(v[0]), "hi" in td.get("class", ""), datum, method)
                    )
    if tides:
        with (dest / "turning_points.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["site", "local_time", "height_m", "is_high", "datum", "method"])
            writer.writerows(tides)
    for ext, pat in [
        (
            "bmkg/bulletin*.html",
            r"^\s*[A-Z0-9-]+\s+(?:INDONESIA|PHILIPPINES)\s+[\d.]+N\s+[\d.]+E\s+[\d.]+\s+\d\d:\d\d\s+Jun \d+, 2026",
        ),
        (
            "noaa/ptwc*.txt",
            r"^\s*.*?\s+\d+\.\d+[NS]\s+\d+\.\d+[EW]\s+\d{4}\s+\d+\.\d+M/.*?FT\s+\d+\s*$",
        ),
    ]:
        for src in sorted(raw.glob(ext)):
            page = (
                html.fromstring(src.read_bytes()).text_content()
                if src.suffix == ".html"
                else src.read_text()
            )
            lines = [s for s in page.splitlines() if re.search(pat, s)]
            if lines:
                target = dest / src.parent.name / (src.stem + ".txt")
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=Path(os.environ.get("OBS_WORK", ROOT / "work")) / "download"
    )
    parser.add_argument(
        "--reduce", type=Path, help="read a local archive of the bulletins and tide tables"
    )
    parser.add_argument("files", choices=sorted(urls), nargs="*")
    args = parser.parse_args()
    if args.reduce:
        reduce(args.reduce, args.out)
        return
    for name in args.files or urls:
        target = args.out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            continue
        with urlopen(
            Request(urls[name], headers={"User-Agent": "Sarangani sea level research"}), timeout=90
        ) as reply:
            body = reply.read()
        if name.startswith("ndbc/") and name.endswith(".txt") and b"2026 06" not in body:
            raise ValueError("No June samples in " + name)
        if name.startswith("noaa/ptwc"):
            # Retain only the bulletin measurement rows.
            lines = [
                s
                for s in body.decode().splitlines()
                if re.search(
                    r"^\s*.*?\s+\d+\.\d+[NS]\s+\d+\.\d+[EW]\s+\d{4}\s+\d+\.\d+M/.*?FT\s+\d+\s*$", s
                )
            ]
            if not lines:
                raise ValueError(name)
            body = ("\n".join(lines) + "\n").encode()
        target.write_bytes(body)
        print(name, len(body))
    if any(name.endswith(".html") or "ptwc" in name for name in args.files or urls):
        reduce(args.out, args.out)


if __name__ == "__main__":
    main()
