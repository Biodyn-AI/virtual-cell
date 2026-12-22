"""Continue the native MCF10A cell and its nine protein synthesis costs through TGFβ withdrawal."""
import argparse
import hashlib
import math
from pathlib import Path

import numpy as np

from calibrate_mcf10a_ndpk import calibrated_parameters
from fit_erk_rna_response import solve
from predict_tgfb_withdrawal import production_parameters
from score_flat90_transfer import RESULTS, require, save
from simulate_mcf10a_gefitinib import finite, funded, restart_ledger
from simulate_mcf10a_tgfb_response import DRIVER, VALIDATED_MEDIUM
from simulate_tgfb_six_day_native import EMT_DRIVER, native_model
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS


def release_input(seconds, half_days):
    if not math.isfinite(seconds) or seconds < 0 or not half_days >= 0:
        raise ValueError("Invalid time since removal or production-memory half-life")
    return 2 ** (-seconds / (half_days * 86400)) if half_days else 0.


class WithdrawalCell(ConcentrationRHS):
    """The receptor/EMT production inputs and absolute EMT clock continue across solves."""
    offset_seconds = 0.
    input_half_days = 0.

    def __call__(self, seconds, amounts):
        signal = release_input(seconds, self.input_half_days)
        self.roadrunner[DRIVER] = signal
        self.roadrunner[EMT_DRIVER] = signal
        return super().__call__(seconds + self.offset_seconds, amounts)


def simulate(duration, grade):
    require(duration in (4, 10, 13, 22), "Unknown induction duration")
    parameters = production_parameters(RESULTS)
    gains = {g: p[0] for g, p in parameters.items()}
    base, xml, _, roster = native_model("augmented", myc_emt=True, production_gains=gains)
    medium = {ligand: VALIDATED_MEDIUM.get(ligand, 0.) for ligand in LIGANDS}
    cell = WithdrawalCell(xml, medium)
    ids = {g: cell.species.index("m_" + g) for g in roster}
    ledger, ledger_hash = finite.load_reference_ledger()
    laws, _, lengths, initial = finite.funding_inputs(xml, ledger, reference_sbml=base, expanded=True)
    capacity, activity = calibrated_parameters(100000, laws["DUSP6"]["source_volume_L"])
    tol = 1e-9 if grade == "tight" else 1e-8

    def segment(start, stocks, clocks, offset, half):
        cell.offset_seconds, cell.input_half_days = offset * 86400, half
        signal = solve(cell, start, clocks, tol, dense=True)
        amounts, check = None, None
        if stocks is not None:
            states, check = funded(signal, cell.species, laws, lengths, stocks, grade, clocks,
                                   parameters=capacity, maximum_minutes=clocks[-1], stop_at_ntp_reserve=True,
                                   positive_stock="F16BP", stop_at_atp_reserve=True)
            check["final_chain_moles_per_litre"] = dict(zip(lengths, states[28:, -1].tolist()))
            if check["reserve_crossing_minutes"] is None:
                amounts = restart_ledger(states[:, -1])
        rna = {g: signal.y[i].tolist() for g, i in ids.items()}
        require(all(min(xs) > 0 for xs in rna.values()), "Invalid RNA abundance")
        return signal.y[:, -1], amounts, rna, check

    prepared, initial_stock, _, preparation = segment(cell.initial_state, initial[grade], [0, 1440], 0, 0.)
    require(initial_stock is not None, "Reserve exhausted during preparation")
    days = [0, 2, 4, 6, 10] if duration <= 10 else [0, 6, 12, 18]
    minutes = [d * 1440 for d in days]
    trajectories, audits = {}, {}
    for exposed in (False, True):
        last, stocks, _, before = segment(prepared, initial_stock, [0, duration * 1440], 0,
                                          math.inf if exposed else 0.)
        methods = {"abrupt": 0., "duration_memory": duration / 2} if exposed else {"vehicle": 0.}
        for name, half in methods.items():
            _, _, rna, after = segment(last, stocks, minutes, duration, half)
            trajectories[name] = rna
            audits[name] = {"induction": before, "recovery": after}
    folds = {name: {g: np.log2(np.array(curve) / trajectories["vehicle"][g]).tolist()
                    for g, curve in trajectories[name].items()} for name in ("abrupt", "duration_memory")}
    return {"days_on": duration, "days_off": days, "rna_log2": folds, "audit": audits,
            "grade": grade, "preparation": preparation, "ledger_sha256": ledger_hash,
            "sbml_sha256": hashlib.sha256(xml.encode()).hexdigest(), "native_states": len(cell.species),
            "chain_lengths": lengths, "ndpk_capacity": activity, "omitted_study": "GSE145850"}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--days-on", required=True, type=int, choices=(4, 10, 13, 22))
    cli.add_argument("--grade", choices=("standard", "tight"), default="tight")
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    save(args.output, simulate(args.days_on, args.grade))
