# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""GEBCO 2025 elevation on 15 arcsecond pixels over 118-136 E and 2 S-16 N, from the tiles of the GMT data server.

Run: python3 gebco_subset.py --tiles DIR --out gebco_15s.npy
The nine JPEG 2000 tiles of the product earth_gebco_15s_p that cover the area are kept in DIR; a tile missing
there is downloaded from the GMT data server. Every tile is checked against the SHA-256 sum of the tile used
in the paper. The result is a 4320 by 4320 array of 16-bit integers, elevation in metres (positive up),
rows from south to north, pixel centres at 118 + (i + 0.5)/240 E and -2 + (j + 0.5)/240 N. Reading the tiles
needs Pillow with JPEG 2000 support.
"""

import argparse
import hashlib
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

SERVER = "https://oceania.generic-mapping-tools.org"
PRODUCT = "earth_gebco"
BOUNDS = (118, 136, -2, 16)
SHA256 = {
    "S10E110": "5f58f0b21552e43a54a0bbb3632dad76801d461d1411162edf7a6a96eca20aac",
    "S10E120": "c03d1780ff33b0e41a6fd2b2e3e94aacf5f9960efaee775cc1434f3d87acf94a",
    "S10E130": "ecf05478cbe2504f39a3077f46b5c0092db1ecc04bb8fb490ec364d26c6f53fc",
    "N00E110": "60b3141e11578724f2759af1f27904442b1895018cb4989a80384cb7410291c9",
    "N00E120": "0bb84c155f27e3017a8c8744d048df8b2fda7fb4bc3e8699014669383b611dc8",
    "N00E130": "4840619d27a9c33e5c8f6ff4aaf7c48bb4bd23c40d46eab7a8099f219a689e5a",
    "N10E110": "bf675813575d946e8bbd58969001dcc54e69713da518ce39f7b4aab680120573",
    "N10E120": "08327d89b8faaa86f9c40c70ac637c982d6b126a6c1414949ce11e11d68d186a",
    "N10E130": "cefbb5c82206d920705f71c649a2918f1c88ff433478b1289a58bc5a160cf51f",
}


def get(url):
    for n in range(4):
        try:
            with urllib.request.urlopen(url, timeout=90) as f:
                return f.read()
        except OSError:
            if n == 3:
                raise
            time.sleep(1 + n)


def build(tiles, out, bounds=BOUNDS):
    west, east, south, north = bounds
    tiles.mkdir(parents=True, exist_ok=True)
    base = f"{SERVER}/server/earth/{PRODUCT}/{PRODUCT}_15s_p/"
    # The product stores elevation in metres as integers (scale 1, offset 0).
    scale, offset = 1.0, 0.0
    full = np.zeros(((north - south) * 240, (east - west) * 240), dtype=np.int16)
    count = 0
    for lat in range(10 * (south // 10), north, 10):
        for lon in range(10 * (west // 10), east, 10):
            name = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}E{lon:03d}"
            tile = f"{name}.{PRODUCT}_15s_p.jp2"
            path = tiles / tile
            if not path.exists():
                print("downloading", tile, flush=True)
                path.write_bytes(get(base + tile))
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            if sha != SHA256[name]:
                raise SystemExit(f"{path}: SHA-256 {sha} differs from the tile used in the paper")
            with Image.open(path) as ds:
                # Pillow decodes signed 16-bit JPEG 2000 into unsigned samples.
                # The tile name fixes the southwest corner of these checked files.
                assert ds.size == (2400, 2400) and ds.mode == "I;16"
                a, b = max(lon, west), min(lon + 10, east)
                c, d = max(lat, south), min(lat + 10, north)
                crop = ds.crop(
                    ((a - lon) * 240, (lat + 10 - d) * 240, (b - lon) * 240, (lat + 10 - c) * 240)
                )
                tiledata = (np.asarray(crop, dtype=np.int32) - 32768).astype(np.int16)
                full[(c - south) * 240 : (d - south) * 240, (a - west) * 240 : (b - west) * 240] = (
                    tiledata[::-1] * scale + offset
                )
                count += tiledata.size
    assert count == full.size
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, full)
    print(out, full.shape, full.min(), full.max(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--tiles",
        default=Path(__file__).resolve().parents[1] / "work/tiles",
        help="folder for the GEBCO tiles",
    )
    parser.add_argument(
        "--out",
        default=Path(__file__).resolve().parents[1] / "data/gebco_15s.npy",
        help="output array (.npy)",
    )
    args = parser.parse_args()
    build(Path(args.tiles), Path(args.out))
