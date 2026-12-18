# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Pakiputan channel depths, Davao crest times and waveform misfits."""

import numpy as np
import pandas as pd
from scipy.ndimage import label

from depths import DATA, RESULTS, elevations, mean4
from davao_timing import NESTED, measure
from instruments import record


def through(wet):
    """Is there a south-to-north wet path through shared cell edges?"""
    components, _ = label(wet)
    return "open" if (set(components[0]) & set(components[-1])) - {0} else "closed"


def table():
    lon, lat, old, new = elevations()
    nodes = pd.read_csv(DATA / "nodes.csv")
    depths = pd.read_csv(DATA / "depths.csv")
    changes = pd.read_csv(DATA / "patch.csv")
    tide = pd.read_csv(DATA / "tide.csv").observed_minus_predicted_min
    t, _, obs = record("Davao", 80)
    t = t[-80:]
    gap = t[(t >= 48.) & (t <= 53.) & np.isnan(obs)]
    stats = measure()
    lines = ["Mean of four pixel elevations compared with the unit grid (sign reversed)",
             "Grid       Equal within 1 cm       Maximum difference (m)    Pixels     Nodes"]
    for year, field, key in [(2025, old, "tile_mean4_m"), (2026, new, "gebco2026_mean4_m")]:
        depth = mean4(field)
        np.testing.assert_array_equal(depth.ravel(), nodes[key])
        d = abs(depth.ravel() - nodes.unit_depth_m.to_numpy())
        lines.append(f"GEBCO {year}  {(d < .01).sum():3d} of {d.size} ({100*np.mean(d < .01):5.1f}%)"
                     f"              {d.max():8.3f}             {through(field < 0):8}   {through(depth > 0)}")
    lines.extend(["", "Channel pixels (positions in degrees, elevation positive upwards)",
                  "Latitude  Longitude     2025 (m)   2026 (m)"])
    for i, j in [(2, 9), (3, 8), (3, 9), (4, 9), (4, 10), (5, 9), (5, 10)]:
        lines.append(f"{lat[i]:8.5f}  {lon[j]:9.5f}   {old[i,j]:+8d}   {new[i,j]:+8d}")
    lines.extend(["", "Survey stations in July 2019 (depth positive downwards)",
                  "Station    Latitude    Longitude     Depth (m)"])
    for r in depths[depths.DVO.isin((1, 5, 13))].itertuples():
        lines.append(f"DVO {r.DVO:02d}    {r.lat:8.5f}    {r.lon:9.5f}       {r.depth_m:5.1f}")
    lines.extend([f"Median of {len(depths)} soundings {depths.depth_m.median():.1f} m, "
                  f"SD02 {depths.SD02_m.median():.2f} m, SD05 {depths.SD05_m.median():.2f} m.",
                  f"The replacement changes {len(changes)} grid nodes and wets "
                  f"{((changes.unit_m <= 0.) & (changes.opening_m > 0.)).sum()} formerly dry nodes.",
                  "", "Davao observations",
                  f"The {len(tide)} tidal offsets have mean {tide.mean():+.4f} min, median {tide.median():+.4f} min "
                  f"and sample standard deviation {tide.std():.4f} min.",
                  f"The rise is {obs[47]:+.5f} m at {t[47]:.1f} min. The gap spans {gap.min():.1f} to "
                  f"{gap.max():.1f} min.", "", "Two-fault source at the unit-grid gauge request",
                  "Raw crest and comparison on measured minutes 23 to 65, with an 80 min filter horizon",
                  "Case           Crest (min)   Misfit ratio   Correlation   Best delay (min)"])
    for key in ("frozen", "opening", "half_open", "outer", "outer04", "nonlinear", "double_402"):
        r = stats.loc[key]
        lines.append(f"{key:14} {r.crest_min:10.3f}       {r.ratio:8.4f}      {r.correlation:8.4f}           {r.delay_min:+3.0f}")
    crest = stats.crest_min
    lines.extend([f"The full depth substitution advances the crest by {crest.frozen - crest.outer:.2f} min "
                  f"and the strait alone by {crest.frozen - crest.opening:.2f} min.",
                  "", "Best six-grid delays at the bay gauge on minutes 23 to 80"])
    for key in NESTED:
        lines.append(f"{key:13} {stats.loc[key, 'delay_min']:+3.0f} min")
    lines.extend(["", "USGS v2 first 2 cm crossing at the unit-grid gauge request"])
    for key in ("COMCOT", "v2_unit", "USGS_v2_402"):
        lines.append(f"{key:13} {stats.loc[key, 'first_2cm_min']:6.3f} min")
    return "\n".join(lines)


if __name__ == "__main__":
    result = table()
    print(result)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "table_strait.txt").write_text(result + "\n")
