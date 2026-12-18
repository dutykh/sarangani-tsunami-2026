# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Read decimal values at the precision distributed in the tables of measurements."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(filename):
    with (HERE / filename).open() as stream:
        return list(csv.DictReader(stream))


def publish(name, table):
    text = "".join("\t".join(row) + "\n" for row in table)
    (HERE / "results" / f"table_{name}.txt").write_text(text)
    print(text, end="")
