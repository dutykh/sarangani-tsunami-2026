# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Compare a fresh solution with the supplied tables and verify the southern exclusion."""

import numpy as np
from invert import invert
from records import get, read
from fit_surface import estimate


def check():
    for name in read("settings").model:
        ref = get(name)
        result = invert(name)
        p = result["slip"]
        err = np.max(abs(ref.slip_m - p.slip_m))
        if err > 0.002:
            raise AssertionError((name, err))
        s = invert(name, north=True)["slip"]
        if abs(s.M500.sum()) > 1.0e-7:
            raise AssertionError("Southern exclusion failed")
        setting = read("settings").set_index("model").loc[name]
        if setting.propagation == "final":
            north = get(name + "_north")
            northerr = np.max(abs(s.slip_m - north.slip_m))
            if northerr > 0.002:
                raise AssertionError("Northern solution changed")
            gain = result["waves"].Talengen_gain.iloc[0]
            if abs(gain - setting.gain) > 0.002:
                raise AssertionError("Talengen amplitude differs")
            ref2 = get(name + "_moment_test").set_index("model").loc["gcmt"]
            cap = invert(name, cap=6.12)["slip"]
            print(
                f"{name}: north slip error {northerr:.4g} m, gain error {abs(gain - setting.gain):.4g}, capped south moment error {abs(cap.M500.sum() - ref2.M500):.4g} x 1e20 N m"
            )
            if abs(cap.M500.sum() - ref2.M500) > 0.002:
                raise AssertionError("Moment ceiling test failed")
        print(name, "largest slip difference in metres", format(err, ".3g"))
    c, obs = estimate()
    ref = get("surface")
    err = np.max(abs(c.amplitude_m - ref.amplitude_m))
    if err > 1.0e-7:
        raise AssertionError(err)
    print("Largest Gaussian coefficient difference in metres", format(err, ".3g"))


if __name__ == "__main__":
    check()
