# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""First-lobe signs and spectral enrichment across gauges, with the three coastal figure spectra."""

import os
import gzip
import shutil
from pathlib import Path
import pandas as pd
from common import ROOT, TAB

OBS = Path(os.environ.get("OBS_WORK", ROOT.parent / "observations/work"))


def main():
    for name in ["packets", "periods", "dart_burst_spectrum", "dart_coarse_spectrum"]:
        shutil.copyfile(OBS / f"{name}.csv", TAB / f"{name}.csv")
    for key in ("TBSSI_rad", "bitu_ras", "davo_ra2"):
        (TAB / (key + ".csv")).write_bytes(
            gzip.decompress((OBS / f"spectra/{key}.csv.gz").read_bytes())
        )
    summary = []
    for path in sorted((OBS / "spectra").glob("*.csv.gz")):
        spec = pd.read_csv(path)
        band = spec[spec.period_min.between(12, 16)].ratio_240
        if not band.notna().any():
            continue
        key = path.name.split(".")[0]
        long = spec[spec.period_min.between(19, 40)]
        i = long.ratio_240.idxmax() if long.ratio_240.notna().any() else None
        summary.append(
            dict(
                channel=key,
                median_ratio_12_16=band.median(),
                peak_ratio_19_40=long.ratio_240.max(),
                peak_period_19_40_min=spec.period_min[i] if i is not None else None,
            )
        )
    data = pd.DataFrame(summary)
    data.to_csv(TAB / "enrichment.csv", index=False, float_format="%.7g")
    print(
        data[
            data.channel.str.startswith(
                ("TBSSI_", "bitu_", "davo_", "mala_", "KMMSI_", "imek_", "kame_", "MRTMI_", "pele_")
            )
        ].to_string(index=False)
    )
    picks = pd.read_csv(OBS / "picks.csv", dtype={"code": str})
    choices = picks.loc[
        picks.first_extremum_m.notna(),
        [
            "code",
            "sensor",
            "grade",
            "first_polarity",
            "resolved_lobe_polarity",
            "first_extremum_min",
            "first_extremum_m",
            "first_amplitude_unc_m",
        ],
    ]
    choices.to_csv(TAB / "first_motion.csv", index=False)
    print(choices.to_string(index=False))


if __name__ == "__main__":
    main()
