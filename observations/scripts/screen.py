# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Compare strongest 60-minute oscillations with equal-length background windows; preserve non-detections."""

from pathlib import Path
import sys, json

sys.path.insert(0, str(Path(__file__).resolve().parent))
from records import ROOT, RES, CLEAN
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from math import radians, sin, cos, asin, sqrt


def dist(a, b, c, d):
    return 12742 * asin(
        sqrt(
            sin(radians(a - c) / 2) ** 2
            + cos(radians(a)) * cos(radians(c)) * sin(radians(b - d) / 2) ** 2
        )
    )


def main():
    st = pd.read_csv(RES / "stations.csv").set_index("code")
    inv = pd.read_csv(RES / "sensor_inventory.csv")
    coverage = pd.read_csv(RES / "station_coverage.csv").set_index("code")
    ncei = json.loads((ROOT / "data/ncei/event6173.json").read_text())["items"]
    res = []
    for code, s in st.iterrows():
        reported = [
            r
            for r in ncei
            if r.get("typeMeasurementId") in (2, 3)
            and dist(s.latitude, s.longitude, r["latitude"], r["longitude"]) < 7
        ]
        names = " | ".join(r["locationName"] for r in reported)
        cs = inv[inv.code == code]
        details = []
        for row in cs.itertuples():
            name = code + "_" + row.sensor
            f = CLEAN / (name + ".csv.gz")
            if name in ("lega_ra2", "mala_prs"):
                continue
            if row.kind != "sea level" or row.dt_min > 5 or not f.exists():
                continue
            d = pd.read_csv(f)
            t = d.minute.to_numpy()
            x = d.residual_m.to_numpy()
            valid = np.isfinite(x)
            if sum(valid) < 240:
                continue
            den = gaussian_filter1d(valid.astype(float), 1.5)
            slow = gaussian_filter1d(np.where(valid, x, 0), 8) / np.maximum(
                gaussian_filter1d(valid.astype(float), 8), 1e-4
            )
            fast = gaussian_filter1d(np.where(valid, x, 0), 1.5) / np.maximum(den, 1e-4)
            band = fast - slow
            keep = valid & (den > 0.7)
            num = uniform_filter1d(np.where(keep, band**2, 0), 60)
            dnom = uniform_filter1d(keep.astype(float), 60)
            rms = np.sqrt(np.maximum(num, 0) / np.maximum(dnom, 0.01))
            rms[dnom < 0.75] = np.nan
            a = max(30, (s.distance_km - 150) / 15)
            before = (t >= max(-6 * 1440, t.min() + 30)) & (t < -30) & np.isfinite(rms)
            after = (t >= a) & (t < 720 - 30) & np.isfinite(rms)
            if before.sum() < 200 or after.sum() < 60:
                continue
            q = np.quantile(rms[before], 0.99)
            ids = np.flatnonzero(after)
            i = ids[np.argmax(rms[ids])]
            v = rms[i] / max(q, 0.0005)
            details.append((row.sensor, v, t[i], rms[i], q))
        best = max(details, key=lambda v: v[1]) if details else ("", np.nan, np.nan, np.nan, np.nan)
        available = coverage.loc[code] if code in coverage.index else None
        if available is None or not available.n_windows:
            grade = "request missing"
        elif not available.n_rows:
            grade = "empty IOC reply"
        elif names and any(r.get("runupHt") is not None for r in reported):
            grade = "agency reported near these coordinates"
        elif best[1] >= 1.6:
            grade = "screen positive; attribution unconfirmed"
        elif details:
            grade = "no robust excess in screen"
        else:
            grade = "insufficient valid high-rate sea level"
        if code in ("dgum", "dgum2"):
            grade = "IOC mirror of DART 52405"
        if code in ("dryu", "dryu2"):
            grade = "IOC mirror of 21420, candidate on NDBC record"
        if code in ("djve", "djve2"):
            grade = "IOC mirror of 56003, 15 min only"
        res.append(
            dict(
                code=code,
                station=s["name"],
                km=s.distance_km,
                agency_nearby=names,
                assessment=grade,
                sensor=best[0],
                max_rms_over_bg99=best[1],
                window_center_min=best[2],
                event_max_rms_m=best[3],
                background_p99_rms_m=best[4],
            )
        )
    pd.DataFrame(res).to_csv(RES / "regional_screen.csv", index=False, float_format="%.5g")


if __name__ == "__main__":
    main()
