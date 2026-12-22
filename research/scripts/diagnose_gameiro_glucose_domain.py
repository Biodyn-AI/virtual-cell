"""Trace a strict-domain BDF trial in zero glucose without changing the native reaction laws."""
import argparse
from functools import partial
from unittest.mock import patch

import numpy as np
from vhcell.finite_metabolic_solver import bounded_jacobian
from scipy.integrate import solve_ivp
from scipy.integrate._ivp.bdf import BDF

from forecast_gameiro_glucose import (BATHS, CLOCK, FREEZE, RESULTS, ConcentrationRHS, LIGANDS, background,
                                      build_research_profile, finite, glucose_boundary, solve)
from score_flat90_transfer import require, save, sha

FROZEN_SHA = "a5991997396322f9131dac245b5f9b6891e6a78112096ea71aa8624f3ed4f18b"


def rejected_trial(exc):
    """SciPy may ask for a rate at an invalid Newton or Jacobian trial before accepting the step."""
    failure = {"error": str(exc)}
    tb = exc.__traceback__
    solver = trial = active = names = None
    while tb is not None:
        frame = tb.tb_frame
        local = frame.f_locals
        if frame.f_code.co_name == "_step_impl" and isinstance(local.get("self"), BDF):
            solver = local["self"]
        if frame.f_code.co_name == "_dense_num_jac":
            failure["scipy_dense_finite_difference_trial"] = True
        if frame.f_code.co_name == "reduced":
            active = local["active"]
            trial = local["state"]
            failure["rejected_trial_minute"] = float(local["minute"])
            names = local.get("names", names)
        if frame.f_code.co_name == "funding_simulation":
            names = local["names"]
        tb = tb.tb_next
    if solver is not None and trial is not None and names is not None:
        failure["last_accepted_minute"] = float(solver.t)
        failure["last_accepted_M"] = {names[i]: float(value) for i, value in zip(active, solver.y) if i < 27}
        failure["rejected_trial_M"] = {name: float(value) for name, value in zip(names[:27], trial)}
    return failure


def bounded_solve(rhs, *args, **options):
    scales = np.asarray(options["atol"]) / options["rtol"]
    return solve_ivp(rhs, *args, jac=bounded_jacobian(rhs, scales), **options)


def run(zero_bath_recovery=False):
    require(sha(FREEZE) == FROZEN_SHA, "Changed prospective forecast")
    source = background()
    model, _ = build_research_profile(source, "flat90-pol2", RESULTS)
    ledger, _ = finite.load_reference_ledger()
    laws, _, lengths, initial = finite.funding_inputs(model, ledger, reference_sbml=source, expanded=True)
    ligands = {"E": 31.2, "INS": 1722.}
    rhs = ConcentrationRHS(model, {key: ligands.get(key, 0.) for key in LIGANDS})
    records = {}
    for grade, rtol in (("standard", 1e-9), ("tight", 1e-11)):
        conditioned = solve(rhs, rhs.initial_state, [0, 1440], rtol).y[:, -1]
        for ligand, dose in ligands.items():
            conditioned[rhs.species.index(ligand)] = dose
        signal = solve(rhs, conditioned, CLOCK, rtol, dense=True)
        starved = glucose_boundary(initial[grade], list(finite.NAMES), BATHS["no_glucose"])
        attempts = {}
        for cap in (("log_glucose",) if zero_bath_recovery else (None, .25, "bounded")):
            callback = solve_ivp if cap is None else partial(solve_ivp, max_step=cap)
            if cap == "log_glucose":
                callback = solve_ivp
            if cap == "bounded":
                callback = bounded_solve
            with patch.object(finite, "solve_ivp", callback):
                try:
                    stock, diagnostics = finite.funding_simulation(signal, rhs.species, laws, lengths, starved,
                                                                  grade, True, minutes=CLOCK, max_minutes=CLOCK[-1],
                                                                  zero_glucose_solver=zero_bath_recovery)
                    report = {"minutes": CLOCK, "stocks_M": {name: stock[i].tolist() for i, name in enumerate(finite.NAMES[:28])},
                              "chain_mol": {g: stock[i+28].tolist() for i,g in enumerate(laws)}, "diagnostics": diagnostics}
                except (ValueError, FloatingPointError) as exc:
                    report = rejected_trial(exc)
            attempts[str(cap)] = report
            print(grade, cap, report.get("error"), report.get("last_accepted_minute"),
                  report.get("last_accepted_M", {}).get("NTP"), report.get("rejected_trial_M", {}).get("NTP"), flush=True)
        records[grade] = attempts
    evidence = {"frozen_sha256": FROZEN_SHA, "max_step_sensitivity_minutes": .25, "grades": records}
    if zero_bath_recovery and all("minutes" in r["log_glucose"] for r in records.values()):
        for field, floor in (("stocks_M",1e-10),("chain_mol",1e-26)):
            a,b = [np.array(list(records[grade]["log_glucose"][field].values())) for grade in ("standard","tight")]
            error = finite.energy.scaled(np,a,b,floor)
            require(error <= 1, "Recovered starvation trajectory failed standard/tight comparison")
            evidence[field + "_scaled_error"] = error
    return evidence


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--zero-bath-recovery", action="store_true")
    recovery = cli.parse_args().zero_bath_recovery
    name = "gameiro_zero_glucose_recovered" if recovery else "gameiro_zero_glucose_trial_diagnostic"
    save(RESULTS/(name+".json.gz"), run(recovery))
