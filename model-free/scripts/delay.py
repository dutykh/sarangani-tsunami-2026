# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Phase and group delays on a uniform-depth path to DART 52405."""

import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import optimize

RES = Path(os.environ.get("TRAVEL_WORK", Path(__file__).resolve().parents[1] / "work"))


def main():
    RES.mkdir(parents=True, exist_ok=True)
    # At 4 km, the ordinate in Watada et al., Fig. 5b changes slowly across 12–16 min. The stratification increment is separate from the homogeneous PREM ocean.
    out = []
    g = 9.822
    path = Path(__file__).resolve().parents[2] / "observations/data/dart_path.csv"
    L = pd.read_csv(path).path_km.item() * 1000
    for dep in [3000, 4000, 5000, 5800]:
        c0 = np.sqrt(g * dep)
        long = L / c0 / 60
        for T in [12, 14, 16, 18]:
            om = 2 * np.pi / (60 * T)
            k = optimize.brentq(lambda k: g * k * np.tanh(k * dep) - om**2, 1e-6, 0.01, xtol=1e-15)
            cp = om / k
            cg = cp * (1 + 2 * k * dep / np.sinh(2 * k * dep)) / 2
            # Approximate 4 km curve reads at 720,840,960,1080 s. Depth-normalized phase shift from Watada Sec. 4.2 is nearly independent of depth for fixed distance.
            elastic = np.interp(T, [12, 14, 16, 18], [0.20, 0.24, 0.29, 0.34])
            grav = np.interp(T, [12, 14, 16, 18], [0.065, 0.075, 0.09, 0.10])
            comp = np.interp(T, [12, 14, 16, 18], [0.585, 0.595, 0.600, 0.605])
            fraction = (elastic + grav + comp) / np.sqrt(g * 4000) + 0.0015
            t4 = L / np.sqrt(g * 4000) / 60
            out.append(
                dict(
                    depth_m=dep,
                    period_min=T,
                    longwave_min=long,
                    waterwave_phase_delay_min=L / cp / 60 - long,
                    waterwave_group_delay_min=L / cg / 60 - long,
                    elastic_min=t4 * elastic / np.sqrt(g * 4000),
                    gravity_potential_min=t4 * grav / np.sqrt(g * 4000),
                    water_compression_min=t4 * comp / np.sqrt(g * 4000),
                    water_stratification_min=t4 * 0.0015,
                    total_phase_min=L / cp / 60 - long + t4 * fraction,
                )
            )
    pd.DataFrame(out).to_csv(RES / "dart_delay.csv", index=False, float_format="%.5f")

    print(pd.DataFrame(out).query("depth_m==4000 and period_min==14").to_string(index=False))


if __name__ == "__main__":
    main()
