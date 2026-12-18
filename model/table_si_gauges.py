# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Tabulate the initial gauge sites, depths and relocations for the Supporting Information."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def correction(gid, rows, sill):
    r = rows[gid]
    if gid == 1:
        p = rows[101]
        return (f"Pier dry, pond sill {sill:.1f} m, companion in {p['corrected_model_depth_m']:.2f} m "
                f"({p['node_to_instrument_km']:.2f} km from pier)")
    if gid == 2:
        p = rows[102]
        return (f"Radar in about 10 m, site {-r['corrected_model_depth_m']:.1f} m above sea, "
                f"companion in {p['corrected_model_depth_m']:.2f} m ({1000*p['node_to_instrument_km']:.0f} m away)")
    if gid == 24:
        p = rows[124]
        return (f"Latitude {r['supplied_lat_deg']:.2f}° for {r['corrected_lat_deg']:.3f}° N, "
                f"NCEI site ({-r['corrected_model_depth_m']:.2f} m land), "
                f"companion in {p['corrected_model_depth_m']:.2f} m ({p['node_to_instrument_km']:.2f} km away)")
    if r["change"] == "moved":
        moved = f"Moved {r['shift_from_supplied_km']:.2f} km to "
        depth = f"{r['corrected_model_depth_m']:.2f} m"
        return moved + (f"water ⩾ 5 m deep ({depth})" if gid in (22, 25) else depth)
    return "None (reference point without instrument)" if gid == 16 else "None"


def main():
    with (HERE / "gauges" / "gauge_corrections.csv").open() as f:
        rows = {int(r["gauge"]): {k: float(v) if v and k.endswith(("_deg", "_m", "_km")) else v
                                 for k, v in r.items()} for r in csv.DictReader(f)}
    with (HERE / "results" / "talengen.csv").open() as f:
        sill = float(next(csv.DictReader(f))["sill_m"])
    lines = [f"{'Gauge':16} {'Point (°N, °E)':20} {'Depth (m)':14} Correction"]
    for gid, r in rows.items():
        if gid >= 100:
            continue
        loc = f"{r['supplied_lat_deg']:.4f}, {r['supplied_lon_deg']:.4f}"
        h = r["supplied_model_depth_m"]
        depth = f"{h:.2f}" if h > 0 else f"land, {-h:.2f}"
        lines.append(f"{r['station']:16} {loc:20} {depth:14} {correction(gid, rows, sill)}")
    output = "\n".join(lines) + "\n"
    (HERE / "results" / "table_si_gauges.txt").write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
