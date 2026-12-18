# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Check the recomputed displacements, models, predictions, diagnostics and individual draws."""
import argparse

import numpy as np

from files import DATA, MODELS, REG, WORK, records
from inversion import phase_randomise, reverse_truth, moment_stats
from operators import geometry


def check_arrays(reference, test, atol):
    with np.load(reference) as ref, np.load(test) as run:
        assert set(ref.files) == set(run.files), test.name
        for key in ref.files:
            expected, actual = ref[key], run[key]
            if expected.dtype.kind in "iUS":
                np.testing.assert_array_equal(actual, expected)
            else:
                np.testing.assert_allclose(actual, expected, atol=atol, rtol=1e-10, equal_nan=False)
                print(f"{test.name} {key}, maximum absolute change {np.abs(actual-expected).max():.3g}")


def check_csv(reference, test, limit=None):
    expected = records(reference)
    if limit is not None:
        expected = [r for r in expected if int(r["draw"]) <= limit]
    actual = records(test)
    assert len(actual) == len(expected) > 0, test.name
    assert list(actual[0]) == list(expected[0]), test.name
    changes, maximum = 0, 0.
    for i, (new, old) in enumerate(zip(actual, expected)):
        for key in old:
            if new[key] == old[key]:
                continue
            if key in ("draw", "station", "test", "case", "model"):
                raise AssertionError((test.name, i, key))
            a, b = float(new[key]), float(old[key])
            # The stored draws have seven significant digits. At the lowest
            # smoothing the noiseless R2 solution is particularly sensitive.
            if "draw" in old:
                atol = 2e-5 if "percent" in key and old["draw"] == "0" else 1e-7
                rtol = 1e-6
            else:
                atol, rtol = 1e-8, 1e-8
            if not np.isfinite(a) or abs(a-b) > atol + rtol*abs(b):
                raise AssertionError((test.name, i, key, a, b))
            maximum = max(maximum, abs(a-b))
            changes += int(a != b)
    print(f"{test.name}, {len(actual)} rows, {changes} changed values, maximum absolute change {maximum:.4g}")


def invariants():
    rng = np.random.default_rng(123)
    for length in (153, 300):
        signal = rng.normal(size=length)
        noisy = phase_randomise(signal, rng)
        np.testing.assert_allclose(abs(np.fft.rfft(noisy)), abs(np.fft.rfft(signal)), atol=1e-11)
    D = geometry(4)
    with np.load(WORK / "regional_slip.npz") as models:
        for pct in (3, 6, 9, 12):
            x, _ = reverse_truth(models["R1_north"], models["R1_full"], D, pct/100)
            np.testing.assert_allclose(moment_stats(x, D)[2], pct, atol=1e-12, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, help="Check a run with N noisy draws per test")
    args = parser.parse_args()
    invariants()
    check_arrays(REG / "obs_regional.npz", WORK / "obs_regional.npz", 1e-10)
    for name in ("regional_slip.npz", "p_traces.npz"):
        check_arrays(DATA / name, WORK / name, 1e-8)
    check_csv(MODELS / "abic_R2_long.csv", WORK / "abic_R2_long.csv")
    for name in ("regional_lags", "regional_fits", "late_moment", "loso_cv", "seismic_fits",
                 "teleseismic_stations", "moment_constraint", "moment_constraint_full"):
        check_csv(DATA / f"{name}.csv", WORK / f"{name}.csv")
    for ref in sorted((DATA / "null_tests").glob("*.csv")):
        check_csv(ref, WORK / "null_tests" / ref.name, args.draws)
