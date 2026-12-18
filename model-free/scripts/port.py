# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.

"""Reduce the Talengen field to the exit section used by the ridge calculations."""

from common import ARR, TAB, globe, np


def main():
    x, y, _ = globe()
    a = np.load(ARR / "station_seconds/TBSSI.npy", mmap_mode="r")
    i = (x > 124.7) & (x < 126.5)
    j = (y > 3.1) & (y < 4.3)
    np.savez_compressed(TAB / "talengen.npz", lon=x[i], lat=y[j], seconds=a[np.ix_(j, i)])


if __name__ == "__main__":
    main()
