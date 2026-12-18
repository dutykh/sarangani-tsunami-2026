# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Coseismic displacements in millimetres. The missing north component at Davao stays unspecified."""

from decimal import Decimal as D
from readings import rows, publish

PLACES = {
    "PGEN": "General Santos",
    "PMAI": "Maitum",
    "PTCG": "Tacurong",
    "PDIG": "Digos",
    "PDAV": "Davao",
}
SOURCES = {"A": "NAMRIA", "B": "NGL", "C": "Earlier KK"}


def component(r, axis):
    value = r[axis + "_m"]
    if not value:
        return "Not given"
    uncertainty = r["sigma_" + axis[0] + "_m"]
    result = f"{1000 * D(value):+.0f}"
    if uncertainty:
        result += f" ± {1000 * D(uncertainty):.0f}"
    return result


def main():
    table = [["Station", "Place", "East (mm)", "North (mm)", "Up (mm)", "Source"]]
    measurements = rows("data/field/gnss_offsets.csv")
    for code, place in PLACES.items():
        for r in measurements:
            if r["station"] == code:
                table.append(
                    [
                        code,
                        place,
                        *(component(r, a) for a in ["east", "north", "up"]),
                        SOURCES[r["source"]],
                    ]
                )
    publish("gnss", table)


if __name__ == "__main__":
    main()
