# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Best capped fit in each fault family, ranked by spatial prediction error."""

import json
from records import get, print_table


def table():
    fits = get("fit_misfits").set_index("model")
    grid = get("capped_search")
    chosen = grid.sort_values("cv").drop_duplicates("family")
    names = {
        "pair": "Two faults",
        "east": "One plane dipping east",
        "west": "One plane dipping west",
        "slab": "Cotabato interface (Slab2)",
    }
    yield ["Family", "Score", "χ²", "Scene 6 (mm)", "Scene 7 (mm)", "GNSS (mm)", "Slip (m)"]
    for q in chosen.itertuples():
        title = names[q.family]
        if q.family != "slab":
            title += ", " + " + ".join(
                "/".join(f"{x:g}" for x in a[1:4]) for a in json.loads(q.args)
            )
        r = fits.loc[q.family]
        assert abs(q.chi - r.chi2) < 1.0e-5
        yield [
            title,
            f"{q.cv:.0f}",
            f"{q.chi:.0f}",
            f"{r.sb6_wrms_mm:.1f}",
            f"{r.sb7_wrms_mm:.1f}",
            f"{r.GNSS_wrms_mm:.1f}",
            f"{q.peak_m:.1f}",
        ]


if __name__ == "__main__":
    print_table("landgeometry", table())
