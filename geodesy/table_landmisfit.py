# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Earlier sources with the scene planes refitted and layered scalar moments."""

from records import get, print_table


def table():
    fits = get("fixed_misfits").set_index("model")
    moments = get("fixed_moments").query("rigidity=='local'").set_index("model")
    names = {
        "KK_USGS": "KK, USGS plane",
        "KK_best": "KK, best plane",
        "KK4": "KK, all data",
        "USGS1": "USGS v1",
        "USGS2": "USGS v2",
    }
    yield ["Source", "Scene 6 (mm)", "Scene 7 (mm)", "GNSS (mm)", "χ²", "M₀ (10²⁰ N m)"]
    for key, r in fits.sort_values("chi2").iterrows():
        yield [
            names[key],
            f"{r.sb6_wrms_mm:.1f}",
            f"{r.sb7_wrms_mm:.1f}",
            f"{r.GNSS_wrms_mm:.1f}",
            f"{r.chi2:.0f}",
            f"{moments.loc[key].moment_1e20:.2f}",
        ]


if __name__ == "__main__":
    print_table("landmisfit", table())
