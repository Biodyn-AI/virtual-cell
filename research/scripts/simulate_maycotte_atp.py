"""Freeze three effective ATP-demand forecasts before reading the independent cell assay."""
import argparse
from hashlib import sha256
import math

import numpy as np

from fit_erk_rna_response import background, solve
from forecast_gameiro_glucose import finite, glucose_boundary
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha
from simulate_paul_glycolytic_atp import per_thousand_cells, summarize_flux
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

PLAN = ROOT/"docs/MAYCOTTE_GLYCOLYTIC_ATP_PROTOCOL.md"
PAUL = RESULTS/"paul_glycolytic_ATP_review.json.gz"
FULL_CLOCK = [0, 1, 5, 15, 30, 60, 120, 240, 480, 720, 1440]
ASSAY_CLOCK = [0, 1, 5, 15, 30, 40, 45]
STOCKS = ("ATP","ADP","AMP","Glucose","F16BP","Phosphate","NTP","NDP","Lactate")


def effective_demand(original, measured, native):
    if not all(math.isfinite(v) and v > 0 for v in (measured, native, original["ATPase_Vmax"])):
        raise ValueError("Positive measured and native fluxes required")
    return {**original, "ATPase_Vmax":original["ATPase_Vmax"] * measured/native}


def run(grade, bounded=False):
    source = background()
    model, _ = build_research_profile(source, "flat90-pol2", RESULTS)
    ledger, ledger_hash = finite.load_reference_ledger()
    laws, _, lengths, starting = finite.funding_inputs(model, ledger, reference_sbml=source, expanded=True)
    doses = {"E":3.12, "INS":1722.}
    rhs = ConcentrationRHS(model, {g:doses.get(g,0.) for g in LIGANDS})
    tolerance = 1e-9 if grade=="standard" else 1e-11
    growth = solve(rhs, rhs.initial_state, FULL_CLOCK, tolerance, dense=True)
    carry = growth.y[:, -1].copy()
    for ligand in doses:
        carry[rhs.species.index(ligand)] = 0.
    assay = solve(rhs, carry, ASSAY_CLOCK, tolerance, dense=True)
    initial = glucose_boundary(starting[grade], list(finite.NAMES), .0175)
    parent = finite.core.nominal_parameters()
    reference = read_json(PAUL)
    forecasts = reference["per_1000_cell_forecasts"]
    parameters = {"native":parent}
    for key, observed, name in (("rest_rescaled","Quiescent","quiescent"),("mitogen_rescaled","EV","native_mitogen")):
        parameters[key] = effective_demand(parent, reference["measurement"][observed]["mean"], forecasts[name]["native"])
    arms = {}
    for name, setting in parameters.items():
        condition = {"ATPase_Vmax":setting["ATPase_Vmax"], "scale":setting["ATPase_Vmax"]/parent["ATPase_Vmax"]}
        fields = initial.copy()
        for phase, signal, clocks in (("growth",growth,FULL_CLOCK), ("assay",assay,ASSAY_CLOCK)):
            if phase=="assay":
                fields = glucose_boundary(fields, list(finite.NAMES), .010)
            failures = {}
            for stop in range(len(clocks),1,-1):
                minutes = clocks[:stop]
                try:
                    concentrations, audit = finite.funding_simulation(signal, rhs.species, laws, lengths, fields,
                        grade, True, minutes=minutes, max_minutes=clocks[-1], parameters=setting,
                        bounded_numeric_jacobian=bounded)
                    break
                except (ValueError, FloatingPointError) as error:
                    from diagnose_gameiro_glucose_domain import rejected_trial
                    failures[minutes[-1]] = rejected_trial(error)
            else:
                condition[phase] = dict(accepted_minutes=[], failures=failures)
                break
            profiles = []
            for endpoint, column in zip(minutes, concentrations.T):
                stock = dict(zip(finite.core.STATE_NAMES, map(float,column[:27])))
                rates = finite.core.rates(stock, setting)
                state = signal.sol(endpoint*60)
                eif4e = float(state[rhs.species.index("EIF4E")])
                # Native amounts per litre at reported times. The source law is k*m*e/(Km+e)
                # in nM/s, so volume cancels for this concentration-time translation debit.
                debit = 60e-9 * sum(lengths[g]*law["kappa"]*float(state[rhs.species.index(law["mRNA"])])
                                     *eif4e/(law["Km"]+eif4e) for g,law in laws.items())
                flux = summarize_flux(rates, debit)
                profiles.append(dict(selected_stocks_M={k:stock[k] for k in STOCKS},
                    reaction_M_per_min=rates, ATP_ledger_M_per_min=flux,
                    native_volume_net_ATP=per_thousand_cells(flux["net_glycolytic_ATP"],5.25)))
            condition[phase] = dict(accepted_minutes=minutes, failures=failures, profiles=profiles,
                                    audit=audit, finite_states=concentrations.tolist())
            if minutes[-1]!=clocks[-1]:
                break
            fields = np.r_[concentrations[:28,-1],0.]
        arms[name] = condition
    return dict(protocol_sha256=sha(PLAN), calibration_source_sha256=sha(PAUL), model_sha256=sha256(model.encode()).hexdigest(),
                chain_ledger_sha256=ledger_hash, grade=grade, arms=arms, bounded_jacobian=bounded,
                units="pmol/min/1000 cells at 5.25 pL")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grade", choices=["standard","tight"])
    parser.add_argument("--bounded", action="store_true", help="Use fixed positive Jacobian perturbations")
    args = parser.parse_args()
    require(PAUL.exists(), "Missing prior demand calibration source")
    suffix = "bounded" if args.bounded else "trial_diagnostic"
    save(RESULTS/f"maycotte_atp_{args.grade}_{suffix}.json.gz", run(args.grade, args.bounded))
