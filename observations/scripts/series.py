# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Expand the one-minute coastal series, keeping any existing copy intact."""

from pathlib import Path
import gzip


def main():
    path = Path(__file__).resolve().parents[1] / "data/sea_level/coastal_gauges.csv"
    data = gzip.decompress(path.with_suffix(".csv.gz").read_bytes())
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing {path.name} differs from the compressed record.")
    else:
        path.write_bytes(data)
    print(path.name, len(data), "bytes")


if __name__ == "__main__":
    main()
