"""Simulate the two-day growth-factor schedule used to image mammary-cell genealogies."""
import argparse
from pathlib import Path

import numpy as np

from lineage_clock import save
from rb_phase import RB, exchange, pools


def two_days(start, evolve, renew):
    first = evolve(start, np.arange(0, 24.5, .5))
    later = np.arange(24, 48.5, .5)
    # Save the right limit at replacement. The reported nuclear observables
    # are continuous; only free extracellular ligand is reset at this instant.
    return {name: np.hstack((first[:, :-1], evolve(state, later)))
            for name, state in (("single", first[:, -1]), ("refreshed", renew(first[:, -1])))}


def simulate(tolerance):
    from scipy.integrate import solve_ivp
    from fit_erk_rna_response import solve
    from fit_hgf_signal_availability import preparation, FIT, HGF_MASS
    from score_flat90_transfer import read_json, sha
    from vhcell.preincubation import add_ligand_bolus
    from vhcell.signaling_sparse import BoundedSparseJacobian

    cell, _, erk, signature = preparation(tolerance, 1)
    plated = add_ligand_bolus(cell.species, cell.initial_state, "INS", 10000 / 5.808)
    state = exchange(cell, solve(cell, plated, [0, 7 * 60], tolerance).y[:, -1])
    state = exchange(cell, solve(cell, state, [0, 18 * 60], tolerance).y[:, -1])
    jacobian = BoundedSparseJacobian(cell)
    def evolve(start, hours):
        times = hours * 3600
        sol = solve_ivp(cell, (times[0], times[-1]), start, t_eval=times, method="BDF",
                        jac=jacobian, atol=1.e-14, rtol=tolerance)
        if not sol.success or not np.array_equal(sol.t, times) or not np.isfinite(sol.y).all():
            raise ValueError(f"Incomplete native solution: {sol.message}")
        return sol.y
    arms = {}
    availability = read_json(FIT)["fraction"]
    for arm, ligand, dose in (("PBS", "E", 0.), ("EGF", "E", 1.56), ("HGF", "HGF", 40 * availability / HGF_MASS)):
        def renew(s):
            return add_ligand_bolus(cell.species, exchange(cell, s), ligand, dose)
        histories = two_days(renew(state), evolve, renew)
        arms[arm] = {}
        for schedule, states in histories.items():
            rb = {name: states[cell.species.index(name)] for name in RB}
            signal = {"RB": pools(rb)["S807_811_fraction"], "ERK": erk @ states}
            if any(np.any(v <= 0) for v in signal.values()):
                raise ValueError("The log signal model requires positive nuclear and kinase readouts")
            arms[arm][schedule] = {key: value.tolist() for key, value in signal.items()}
    return {"arms": arms, "hours": np.arange(0, 48.5, .5).tolist(), "model_sha256": signature,
            "HGF_fit_sha256": sha(FIT), "rtol": tolerance, "plating_hours": 7, "withdrawal_hours": 18,
            "states": len(cell.species), "script_sha256": sha(Path(__file__))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rtol", type=float, default=1.e-8)
    args = parser.parse_args()
    if not 0 < args.rtol <= .001:
        parser.error("Expected a positive small relative tolerance")
    save(args.output, simulate(args.rtol))
