# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Export the eight coastal sensors and two DART burst records in the formats of the paper."""

import csv
import gzip
import re
from records import RES as RECORDS

GAUGES = [
    ("Davao", "davo", "ra2"),
    ("Talengen", "TBSSI", "rad"),
    ("Bitung", "bitu", "ras"),
    ("Kema", "KMMSI", "rad"),
    ("Bere-Bere", "MRTMI", "rad"),
    ("Malakal", "mala", "ra3"),
    ("Kamesang", "kame", "rad"),
    ("Imekang", "imek", "rad"),
]


def rows_of(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as fh:
        yield from csv.DictReader(fh)


def number(text):
    """Keep integers and words as they are, and write the other numbers with at most eight significant digits."""
    try:
        return text if re.fullmatch(r"-?\d*", text) else f"{float(text):.8g}"
    except ValueError:
        return text


def write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(header)
        out.writerows(rows)


def copy_records(data):
    table = []
    for station, code, sensor in GAUGES:
        for r in rows_of(RECORDS / "cleaned" / f"{code}_{sensor}.csv.gz"):
            if not -6 * 1440 <= float(r["minute"]) <= 1440:
                continue
            if "True" in (r["spike"], r["peer_outlier"]):
                status = "rejected"
            elif r["raw_m"]:
                status = "measured"
            else:
                status = "interpolated" if r["interpolated"] == "True" else "missing"
            table.append(
                [
                    station,
                    sensor,
                    r["utc"],
                    *(number(r[k]) for k in ("minute", "raw_m", "tide_m", "residual_m")),
                    status,
                ]
            )
    write(
        data / "sea_level" / "coastal_gauges.csv",
        ["station", "sensor", "utc", "minutes", "level_m", "tide_m", "detided_m", "status"],
        table,
    )
    write(
        data / "sea_level" / "dart_52405.csv",
        ["utc", "minutes", "level_m", "tide_m", "detided_cm", "bridged"],
        (
            [
                r["utc"],
                *(
                    number(r[k])
                    for k in ("minute", "raw_m", "tide_local140_m", "local140_6_bridged_cm")
                ),
                "yes" if r["seismic_window"] == "True" else "no",
            ]
            for r in rows_of(RECORDS / "dart_cleaned.csv")
        ),
    )


def main():
    copy_records(RECORDS)
    columns = ["utc", "minute", "raw_m", "band_7_24_m", "band_8_28_m", "band_10_30_m", "band_6_36_m"]
    write(
        RECORDS / "sea_level/dart_21420.csv",
        [
            "utc",
            "minutes",
            "level_m",
            "band_7_24_min_m",
            "band_8_28_min_m",
            "band_10_30_min_m",
            "band_6_36_min_m",
        ],
        ([number(r[k]) for k in columns] for r in rows_of(RECORDS / "dart_21420_regional.csv.gz")),
    )
    with (RECORDS / "sea_level/coastal_gauges.csv").open() as stream:
        kept = [r for r in csv.DictReader(stream) if -15 <= float(r["minutes"]) <= 245]
    write(
        RECORDS / "records.csv",
        ["station", "time_min", "detided_m"],
        ([r["station"], r["minutes"], r["detided_m"]] for r in kept),
    )


if __name__ == "__main__":
    main()
