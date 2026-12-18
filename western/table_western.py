# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Western gauge maxima at 2 km and nearshore maxima at 3 km, in metres."""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def table():
    records = pd.read_csv(DATA / "nearfield_maxima.csv")
    models = pd.read_csv(DATA / "sources.csv").set_index("source").directory
    records["model"] = records.source.map(models)
    if records.model.isna().any() or len(records) != 12 * 14:
        raise ValueError("Expected fourteen sites for each of twelve sources")
    wide = records.pivot(index="model", columns="site").reindex(models.values)
    sites = pd.read_csv(DATA / "sites.csv")
    columns = {}
    for name, prefix in (("Kiamba", "Kiamba gauge (model"), ("Maasim", "Maasim"),
                         ("Kalamansig", "Kalamansig gauge (PHIVOLCS")):
        site, = sites.loc[sites.site.str.startswith(prefix), "site"]
        columns[name] = wide["gaugecell_max_2km_m", site]
        columns[name + " median"] = wide["gaugecell_median_2km_m", site]
    locations = pd.read_csv(DATA / "locations.csv").set_index("model")
    columns["PHIVOLCS cell"] = locations.kalamansig_max_m
    gauges = pd.DataFrame(columns)
    fields = sites[sites.kind == "field"]
    coast = wide["coast_max_3km_m"][fields.site].copy()
    coast.columns = ["Santa Clara", "Salaman", "Lanzones", "Tibpuan", "Palimbang",
                     "San Roque", "Kinodalan", "General Santos", "Gumasa"]
    plotted = list(models.iloc[:4]) + list(models.iloc[-4:])
    text = ["Gauge maximum and median in 2 to 30 m depth within 2 km (m)",
            "Observed maxima (m)"]
    for r in sites[sites.kind == "gauge"].itertuples():
        text.append(f"{r.site:<48} {r.observed_m:.2f}")
    distance = records.loc[records.site.str.startswith("Kiamba gauge (PHIVOLCS"), "nearest_wet_km"].unique()
    text.extend([f"The nearest wet cell at Kiamba lies {distance.item():.3f} km from the NCEI coordinates "
                 f"and {locations.kiamba_nearest_wet_km.iloc[0]:.3f} km from the PHIVOLCS coordinates.",
                 "The last column samples the cell nearest the PHIVOLCS coordinates at Kalamansig."])
    for title, frame in [("Gauge cells", gauges), ("Nearshore maximum within 3 km (m)", coast)]:
        if frame is coast:
            frame.loc["reported"] = fields.observed_m.values
        text.extend(["", title, frame.to_string(float_format="{:.3f}".format)])
        if frame is coast:
            frame = frame.drop(index="reported")
        bounds = pd.DataFrame({"figure min": frame.loc[plotted].min(), "figure max": frame.loc[plotted].max(),
                               "all min": frame.min(), "all max": frame.max()})
        text.extend(["", "Ranges across the eight plotted sources and across all twelve",
                     bounds.to_string(float_format="{:.3f}".format)])
    return "\n".join(text)


if __name__ == "__main__":
    output = table()
    print(output)
    path = HERE / "results/table_western.txt"
    path.parent.mkdir(exist_ok=True)
    path.write_text(output + "\n")
