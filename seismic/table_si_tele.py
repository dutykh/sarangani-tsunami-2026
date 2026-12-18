# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Teleseismic station diagnostics at the precision of the Supporting Information."""
from files import DATA, records, report


def main():
    stations = sorted(records(DATA / "teleseismic_stations.csv"), key=lambda r: float(r["azimuth_deg"]))
    lines = ["Teleseismic station diagnostics and moment-constraint sweep",
             "Station  Az.°  Dist.°   VR full  VR north   Gain   CV gain  South peak (s)"]
    for r in stations:
        lines.append(f"{r['station']:<7} {r['azimuth_deg']:>4} {r['distance_deg']:>7} "
                     f"{float(r['VR_extended_plane']):9.3f} {float(r['VR_ended_at_5N']):9.3f} "
                     f"{float(r['gain']):+7.3f} {float(r['left_out_gain']):+8.3f} "
                     f"{float(r['southern_pulse_s']):9.1f}")
    peaks = [float(r["southern_pulse_s"]) for r in stations]
    positive = sum(float(r["left_out_gain"]) > 0 for r in stations)
    lines += [f"Positive held-out gains at {positive} of {len(stations)} stations.",
              f"The southern pulse peaks at {min(peaks):.1f} to {max(peaks):.1f} s after P onset."]
    report("si_tele", lines)


if __name__ == "__main__":
    main()
