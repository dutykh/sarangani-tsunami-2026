# Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh and Amin Rashidi. Distributed under the GNU Lesser General Public License, version 2.1; see LICENSE.
"""Leave out all three components at each regional station, keeping the operator fixed.

Thin on the original row indices. Fit R2 both at the full-sample relative
smoothing and with ABIC re-selected on each training set. Pool by energy.
"""
import numpy as np

from files import N_NORTH, WORK, save_csv
from inversion import ABICSolver, WaveformNNLS, kron_LL, moment_stats
from operators import load_reg


def main():
    D = load_reg()
    Gr, dr, Lp, NW = D["Gr"], D["dr"], D["Lp"], D["NWIN"]
    nN = N_NORTH * 2 * NW
    LL, LLs = kron_LL(Lp, NW), kron_LL(Lp[:N_NORTH, :N_NORTH], NW)
    idx = []
    r0 = 0
    for nm, n_k, _w in D["reg_idx"]:
        idx.append((str(nm), np.arange(r0, r0 + 3 * int(n_k))))
        r0 += 3 * int(n_k)
    thin = np.zeros(len(dr), dtype=bool)
    thin[::10] = True
    rel_obs = {"long": ABICSolver(Gr[::10], Lp, NW).solve(dr[::10])[1]["a2_rel"],
               "short": ABICSolver(Gr[::10, :nN], Lp[:N_NORTH, :N_NORTH], NW).solve(dr[::10])[1]["a2_rel"]}
    rows = []
    acc = {}
    for nm, rows_k in idx:
        train = np.ones(len(dr), dtype=bool)
        train[rows_k] = False
        rec = {"station": nm}
        for plane, ncol, L2, Lpp in (("long", Gr.shape[1], LL, Lp), ("short", nN, LLs, Lp[:N_NORTH, :N_NORTH])):
            G = Gr[:, :ncol]
            x, _ = WaveformNNLS(G[train], L2, 0.03).solve(dr[train])
            ab = ABICSolver(G[train & thin], Lpp, NW)
            y, _ = ab.solve_fixed(dr[train & thin], rel_obs[plane])
            z, inf = ab.solve(dr[train & thin])
            for name, v in (("r1", x), ("r2fixed", y), ("r2abic", z)):
                e = float(np.sum((G[rows_k] @ v - dr[rows_k]) ** 2))
                d2 = float(np.sum(dr[rows_k] ** 2))
                rec[f"{name}_{plane}_heldout_vr"] = 1 - e / d2
                acc.setdefault((name, plane), [0.0, 0.0])
                acc[(name, plane)][0] += e
                acc[(name, plane)][1] += d2
                if plane == "long":
                    rec[f"{name}_long_south_pct"] = moment_stats(v, D)[2]
            rec[f"r2abic_{plane}_a2rel"] = inf["a2_rel"]
        rows.append(rec)
        print(f"{nm} held out, R1 VR {rec['r1_long_heldout_vr']:.4f} extended, "
              f"{rec['r1_short_heldout_vr']:.4f} north", flush=True)
    pooled = {"station": "pooled"}
    for (name, plane), (e, d2) in acc.items():
        pooled[f"{name}_{plane}_heldout_vr"] = 1 - e / d2
    rows.append(pooled)
    for name in ("r1", "r2fixed", "r2abic"):
        print(f"{name}: pooled held-out VR long {pooled[f'{name}_long_heldout_vr']:.4f}, short "
              f"{pooled[f'{name}_short_heldout_vr']:.4f}, gain {pooled[f'{name}_long_heldout_vr'] - pooled[f'{name}_short_heldout_vr']:+.4f}")
    save_csv(WORK / "loso_cv.csv", rows, 6)


if __name__ == "__main__":
    main()
