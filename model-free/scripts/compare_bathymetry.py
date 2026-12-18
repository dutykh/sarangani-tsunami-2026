# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BASE, TAB, globe, gmtgrid, interp, np, writecsv

BOXES = dict(
    ridge=(125.15, 126.05, 3.60, 5.40),
    talaud=(125.85, 126.95, 3.7, 5.1),
    davao=(125.40, 126.25, 5.70, 6.35),
    kiamba=(124.30, 124.95, 5.60, 6.05),
)


def main():
    result = []
    ref = {}
    for name in ("gebco",):
        lon, lat, elev = globe()
        ref[name] = lon, lat, -elev

    for k in ("SD01", "SD02"):
        x, y, h = gmtgrid(BASE / f"bathy.{k}.grd")
        X, Y = np.meshgrid(x, y)
        for label, grid in ref.items():
            refh = interp(grid, X, Y)
            both = (h > 0) & (refh > 0)
            delta = h - refh
            for region, (l, r, b, t) in {"whole": (x[0], x[-1], y[0], y[-1]), **BOXES}.items():
                regionmask = (X >= l) & (X <= r) & (Y >= b) & (Y <= t)
                take = regionmask & both
                v = delta[take]
                result.append(
                    dict(
                        grid=k,
                        reference=label,
                        area=region,
                        n_wet=len(v),
                        wet_land_disagree_pct=round(
                            100 * np.mean(((h > 0) != (refh > 0))[regionmask]), 2
                        ),
                        median_signed_m=round(np.median(v), 2),
                        median_abs_m=round(np.median(abs(v)), 2),
                        p90_abs_m=round(np.percentile(abs(v), 90), 2),
                        rms_m=round(np.sqrt(np.mean(v * v)), 2),
                    )
                )
    writecsv(TAB / "bathymetry_differences.csv", result)
    print(*[r for r in result if r["reference"] == "gebco"], sep="\n")


if __name__ == "__main__":
    main()
