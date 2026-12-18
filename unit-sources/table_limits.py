# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Measure Gaussian projection error, amplitude dependence and the transfer into Talengen harbour."""

import numpy as np

from instruments import mask, resample, tide
from units import DATA, HERE, MINUTE, NAMES, SNAP


def relative(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(a)


def projection(data):
    """Use a common vertical displacement at the receiver, even for the projections."""
    for j, number in enumerate(data["gauge_id"]):
        station = NAMES[number]
        op = tide(station)[mask(station)]
        v = {}
        for name in ("pair", "projection", "fine", "small", "rec_pair", "rec_projection"):
            u = data[name + "_m"][j]
            if name.startswith("rec_"):
                u = resample(station) @ u
            if name == "small":
                u = u / 1.e-4
            v[name] = op @ (u - data["receiver_m"][j])
        errors = [relative(v["pair"], v[name]) for name in ("projection", "fine", "rec_pair")]
        errors.extend(relative(v[name], v["rec_projection"]) for name in ("projection", "small"))
        yield station, np.array(errors) * 100.


def learn(x, y):
    """Fit a causal response with thirteen half-minute coefficients."""
    idx = np.arange(len(x))[:, None] - np.arange(13)
    use = (SNAP >= 21*60) & (SNAP <= 110*60)
    z = np.where(idx >= 0, x[idx], 0.)[use]
    y = y[use]
    gram = (z.T @ z) / (y @ y)
    rhs = (z.T @ y) / (y @ y)
    return np.linalg.solve(gram + .02 * np.trace(gram) / 13. * np.eye(13), rhs)


def harbour(data):
    def filtered(x):
        return tide("Talengen") @ (resample("Talengen") @ x)

    def minimum(key):
        series = filtered(data[key + "_m"])
        return series[(MINUTE >= 88.) & (MINUTE <= 99.)].min()

    use = mask("Talengen")
    for test, train in (("v2", "kk"), ("kk", "v2")):
        response = learn(data[train + "_outer_m"], data[train + "_inside_m"])
        predicted = np.convolve(data[test + "_outer_m"], response)[:len(SNAP)]
        error = relative(filtered(data[test + "_inside_m"])[use], filtered(predicted)[use])
        outer, inner = minimum(test + "_outer"), minimum(test + "_inside")
        yield test, outer, inner, inner / outer, 100. * error
    yield "v2_bay", minimum("v2_bay"), minimum("v2_inside")


def table():
    lines = ["Land source, relative RMS error (%)",
             "Station    12 km     6 km   Reciprocal    Reciprocal 12 km   Reciprocal 12 km scaled"]
    with np.load(DATA / "controls.npz") as d:
        np.testing.assert_array_equal(d["minute"], MINUTE)
        np.testing.assert_array_equal(d["time_s"], SNAP)
        for name, errors in projection(d):
            lines.append(f"{name:9} {errors[0]:6.2f}   {errors[1]:6.2f}       {errors[2]:6.2f}"
                         f"             {errors[3]:6.2f}                    {errors[4]:6.2f}")
        lines.extend(["", "Talengen troughs from 88 to 99 min and transfer between sources",
                      "Source   Outer (m)   Harbour (m)   Factor   Relative RMS with the other filter (%)"])
        for name, outer, inner, *test in harbour(d):
            if name == "v2_bay":
                lines.append(f"The USGS v2 ratio on the nested grids alone is {inner/outer:.3f} "
                             f"({inner:.4f} m versus {outer:.4f} m).")
            else:
                lines.append(f"{name:6}   {outer:8.4f}    {inner:8.4f}    {test[0]:7.3f}    {test[1]:7.3f}")
    return "\n".join(lines)


if __name__ == "__main__":
    result = table()
    print(result)
    out = HERE / "results/table_limits.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text(result + "\n")
