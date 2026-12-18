# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Compare complete sets of scientific CSV and NPZ results, allowing for numerical roundoff."""

import argparse
import csv
from pathlib import Path
import math
import numpy as np


def compare_table(expected, actual):
    with expected.open() as f, actual.open() as g:
        for n, (left, right) in enumerate(zip(csv.reader(f), csv.reader(g), strict=True), start=1):
            for j, (x, y) in enumerate(zip(left, right, strict=True), start=1):
                if x == y:
                    continue
                try:
                    a, b = float(x), float(y)
                    if (
                        math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-8)
                        or math.isnan(a)
                        and math.isnan(b)
                    ):
                        continue
                except ValueError:
                    pass
                raise ValueError(f"{actual.name} row {n}, column {j}: expected {x}, found {y}")


def compare_array(expected, actual):
    with np.load(expected) as left, np.load(actual) as right:
        if set(left) != set(right):
            raise ValueError(f"Different arrays in {actual}")
        for key in left:
            a, b = left[key], right[key]
            if a.dtype.kind in "iub":
                np.testing.assert_array_equal(a, b, err_msg=key)
            else:
                np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8, equal_nan=True, err_msg=key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recorded", type=Path)
    parser.add_argument("computed", type=Path)
    args = parser.parse_args()
    count = 0
    for p in sorted(args.recorded.iterdir()):
        if p.suffix not in [".npz", ".csv"]:
            continue
        q = args.computed / p.name
        if p.read_bytes() != q.read_bytes():
            if p.suffix == ".csv":
                compare_table(p, q)
            else:
                compare_array(p, q)
        count += 1
    if not count:
        raise ValueError(args.recorded)
    print(f"Reproduced {count} tables and arrays.")


if __name__ == "__main__":
    main()
