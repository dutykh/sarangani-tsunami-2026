# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Moment, null count and held-out errors of the four joint sources."""

import numpy as np
from records import get, print_table


def table():
    summary = get("summary").set_index("source")
    names = {
        "double": "Two faults, joint",
        "bend": "Two faults, bent",
        "long": "Continued plane, joint",
        "long_north": "Continued plane, north",
    }
    yield [
        "Geometry",
        "M₀ (10²⁰ N m)",
        "South (%)",
        "Nulls",
        "Scene 6 (mm)",
        "GNSS (mm)",
        "Tsunami (mm)",
        "Gain",
        "Left out",
    ]
    for source, name in names.items():
        r = summary.loc[source]
        key = source.split("_")[0]
        north = source.endswith("_north")
        label = "joint_north" if north else "joint"
        p = get(source)
        mass = p.M.sum()
        south = p.M500.sum() / mass
        gain = get(key + "_models").set_index("model").loc[label, "gain"]
        score = get(key + "_held").set_index("model").loc[label, "sea_cv"]
        np.testing.assert_allclose(
            [mass, 100 * south, gain, score],
            [r.moment_layered_1e20_Nm, r.south_of_5N_pct, r.Talengen_gain, r.held_tsunami_score],
            atol=1.0e-8,
        )
        draws = get(key + "_leakage").frac500
        count = (draws >= south).sum()
        assert len(draws) == 100 and count == r.null_ge_south
        yield [
            name,
            f"{mass:.2f}",
            f"{100 * south:.1f}" if south else "0",
            "" if north else str(count),
            f"{r.sb6_wrms_mm:.1f}",
            f"{r.GNSS_wrms_mm:.1f}",
            f"{r.tsunami_rms_mm_pooled:.0f}",
            f"{gain:.2f}" if gain else "0",
            f"{score:.3f}",
        ]


if __name__ == "__main__":
    print_table("jointfinal", table())
