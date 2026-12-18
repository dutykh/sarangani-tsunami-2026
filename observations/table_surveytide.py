# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Survey tide relative to mean sea level. The error is origin tide minus survey tide."""

from decimal import Decimal as D
from readings import rows, publish


def main():
    table = [["Town", "Earthquake (m)", "Lowest (m)", "Highest (m)", "Possible error (m)"]]
    for r in rows("results/tide_summary.csv"):
        if r["method"] != "FES2022 extrema":
            continue
        e, lo, hi = (D(r[k]) for k in ["event_m", "survey_min_m", "survey_max_m"])
        table.append(
            [
                r["site"].replace("-", " ").title(),
                f"{e:+.3f}",
                f"{lo:+.3f}",
                f"{hi:+.3f}",
                f"{e - hi:+.3f} to {e - lo:+.3f}",
            ]
        )
    publish("surveytide", table)


if __name__ == "__main__":
    main()
