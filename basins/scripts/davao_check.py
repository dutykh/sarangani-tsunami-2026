# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Uniform-depth channel validation of the actual spherical finite-volume open-mouth operator.

Run: python davao_check.py [--out DIR]
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import G, R, TAB, np, output_folder, writecsv
from davao_modes import eigensystem


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", default=TAB, help="folder for the table")
    out = output_folder(parser.parse_args().out)
    checks = []
    for step in (1 / 60, 1 / 120, 1 / 240):
        x = np.arange(125.4, 126.101, step)
        y = np.arange(6.2, 7.401, step)
        X, Y = np.meshgrid(x, y)
        h = np.where((X > 125.58) & (X < 126.0) & (Y >= 6.34) & (Y < 7.251), 10.0, -2.0)
        *_a, records, sh = eigensystem(x, y, h, 6.35, 0.0, k=3)
        # Count wetted cells exactly, including the two half-cell distances to the reflecting and open faces.
        wet = _a[-1]
        L = wet.any(axis=1).sum() * R * np.deg2rad(step)
        analytic = 4 * L / np.sqrt(G * 10) / 60
        numeric = records[0]["period_min"]
        checks.append(
            dict(
                grid_arcsec=3600 * step,
                wet_length_km=L / 1000,
                analytic_min=analytic,
                computed_min=numeric,
                relative_error=numeric / analytic - 1,
            )
        )
        print(
            f"{3600 * step:.0f} arcsec: quarter-wave period {analytic:.4f} min, computed {numeric:.4f} min",
            flush=True,
        )
        assert abs(numeric / analytic - 1) < 0.003
    writecsv(out / "davao_rectangular_check.csv", checks)


if __name__ == "__main__":
    main()
