# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Check the retained event snapshot, gauge times, signed extrema, agency conflicts and exported series."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from records import ROOT, RES, CLEAN


def main():
    sites = pd.read_csv(RES / "station_coverage.csv")
    assert len(sites) == 127 and sites.n_windows.sum() == 166 and (sites.n_rows > 0).sum() == 106
    inventory = pd.read_csv(RES / "sensor_inventory.csv")
    minute = inventory[(inventory.provider == "IOC") & (inventory.dt_min == 1)]
    radar = minute[minute.sensor.str.startswith("ra")]
    assert minute[minute.kind == "sea level"].code.nunique() == 54 and radar.code.nunique() == 43
    overlap = pd.read_csv(RES / "pressure_overlap.csv")
    for key, n in [("dgum", 266), ("dryu", 254)]:
        row = overlap[(overlap.code == key) & (overlap.sensor == "prte")].iloc[0]
        assert row.common_min == row.identical_min == n
    matched = pd.read_csv(RES / "supplied_comparison.csv")
    assert matched.matched.sum() == 18884 and matched.max_difference_m.max() == 0
    picks = pd.read_csv(RES / "picks.csv", dtype={"code": str}).set_index(["code", "sensor"])
    sources = pd.read_csv(RES / "observations.csv", dtype={"code": str})
    assert len(picks) == 241 and len(sources) == 280
    for f in sorted(CLEAN.glob("*.csv.gz")):
        key = f.name.split(".")[0]
        p = picks.loc[tuple(key.rsplit("_", 1))]
        d = pd.read_csv(f)
        t = d.feature_minute
        assert np.allclose(t - d.minute, p.feature_time_adjustment_min, atol=1e-5)
        keep = (t >= 0) & (t < 720) & d.raw_m.notna() & ~d.spike & ~d.peer_outlier
        z = d.residual_m[keep].dropna()
        if len(z):
            assert abs(z.max() - p.crest_12h_m) < 1.1e-5 and abs(z.min() - p.trough_12h_m) < 1.1e-5, key
        assert (RES / "spectra" / (key + ".csv.gz")).is_file()
        with np.load(RES / "wavelets" / (key + ".npz")) as w:
            assert w["amplitude_m"].shape == (len(w["period_min"]), len(w["minute"]))
    dv = pd.read_csv(CLEAN / "davo_rad.csv.gz").set_index("minute").loc[128.3]
    assert dv.peer_outlier and dv.raw_m - dv.tide_m < -1.2
    assert picks.loc[("TBSSI", "rad"), "first_polarity"] == "uncertain"
    bm = sources[sources.station == "MELONGUANE-KEPULUANTALAUD"]
    assert set(bm.height_m) == {0.19, 0.32} and bm.maximum_utc.nunique() == 1
    assert np.allclose(sources.loc[sources.station == "PALELEH", ["lat", "lon"]], [1.045, 121.955])
    nam = sources[(sources.agency == "NAMRIA") & (sources.station == "Davao")].iloc[0]
    assert nam.crest_min == 187.3 and nam.trough_m == -1.22 and pd.isna(nam.trough_utc)
    dart = pd.read_csv(RES / "dart_cleaned.csv")
    assert dart.loc[dart.seismic_window, "sea_level_for_fit_m"].isna().all()
    tide = pd.read_csv(RES / "tide_summary.csv")
    assert np.allclose(tide.bias_max_m, tide.event_m - tide.survey_min_m, atol=2e-5)
    assert len(list(CLEAN.glob("*.csv.gz"))) == 96
    import gzip

    assert (RES / "sea_level/coastal_gauges.csv").read_bytes() == gzip.decompress(
        (ROOT / "data/sea_level/coastal_gauges.csv.gz").read_bytes()
    )
    for path in (ROOT / "data/sea_level").glob("*.csv"):
        assert (RES / "sea_level" / path.name).read_bytes() == path.read_bytes(), path.name
    print(
        "Verified 127 stations, 18,884 common samples, 96 coastal extrema and spectral sets, 241 picks, 280 observations and the signs of the tidal biases."
    )


if __name__ == "__main__":
    main()
