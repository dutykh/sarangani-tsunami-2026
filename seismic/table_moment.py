# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Moment and fit of the four-window teleseismic and geodetic inversion."""
from files import DATA, records, report


def main():
    lines = ["Moment constraint on the extended plane, four windows, P plus geodesy",
             "Weight   M0 (10^20 N m)    Mw   South (%)   P VR    Radar VR"]
    for r in records(DATA / "moment_constraint.csv"):
        lines.append(f"{float(r['weight']):6.1f} {float(r['M0_1e20_Nm']):16.4f} "
                     f"{float(r['Mw']):5.2f} {float(r['south_percent']):10.2f} "
                     f"{float(r['VR_teleseismic']):7.3f} {float(r['VR_radar']):10.3f}")
    report("moment", lines)


if __name__ == "__main__":
    main()
