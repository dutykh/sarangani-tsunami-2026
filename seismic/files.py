# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Paths and plain-text formats of the seismic data."""
import csv
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
REG = DATA / "regional"
MODELS = DATA / "models"
WORK = Path(os.environ.get("SEISMIC_WORK", HERE / "work")).resolve()
N_NORTH = 240
NS = 345
NTR = 1500


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows, digits=None):
    def fmt(value):
        return f"{value:.{digits}g}" if digits and isinstance(value, float) else value

    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: fmt(v) for k, v in row.items()})


def report(name, lines):
    text = "\n".join(lines) + "\n"
    print(text, end="")
    folder = HERE / "results"
    folder.mkdir(exist_ok=True)
    (folder / f"table_{name}.txt").write_text(text, encoding="utf-8")

