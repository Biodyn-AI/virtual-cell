"""Evaluate concentration and per-cell ATP flux against the MCF10A Seahorse assay."""
import argparse
from hashlib import sha256
import math

import numpy as np

from fit_erk_rna_response import background, solve
from forecast_gameiro_glucose import finite, glucose_boundary
from score_flat90_transfer import ROOT, RESULTS, require, save, sha
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

PLAN = ROOT/"docs/PAUL_GLYCOLYTIC_ATP_PROTOCOL.md"
CLOCK = [0, 5, 15, 30, 60, 120, 180, 240]


def summarize_flux(rates, translation_debit):
    payoff = rates["PGK"] + rates["PKM2"]
    investment = rates["HK1"] + rates["PFKP"]
    net = payoff - investment
    derivative = net + rates["AK"] - rates["CK"] - rates["NDPK"] - rates["ATPase"] - translation_debit
    return dict(payoff=payoff, investment=investment, net_glycolytic_ATP=net, lactate_export=rates["MCT"],
                translation_debit=translation_debit, ATP_stock_derivative=derivative)


def per_thousand_cells(flux_M_per_min, volume_pL):
    if not math.isfinite(flux_M_per_min) or not math.isfinite(volume_pL) or volume_pL <= 0:
        raise ValueError("Need a finite signed flux and positive volume")
    return flux_M_per_min * volume_pL * 1000


def run(grade):
    source = background()
    xml, _ = build_research_profile(source, "flat90-pol2", RESULTS)
    ledger, ledger_sha = finite.load_reference_ledger()
    laws, _, lengths, stocks = finite.funding_inputs(xml, ledger, reference_sbml=source, expanded=True)
    zero = {ligand: 0. for ligand in LIGANDS}
    rhs = ConcentrationRHS(xml, zero)
    rtol = 1e-9 if grade == "standard" else 1e-11
    starved = solve(rhs, rhs.initial_state, [0, 2880], rtol, dense=True)
    initial = glucose_boundary(stocks[grade], list(finite.NAMES), .010)
    pre, pre_audit = finite.funding_simulation(starved, rhs.species, laws, lengths, initial, grade, True,
                                               minutes=[0, 2880], max_minutes=2880)
    # Stocks 0..27 include the phosphate accounting coordinate. Chain meters are relative
    # to each treatment interval, so start those new clocks at zero in all arms.
    stock = np.r_[pre[:28, -1], 0.]
    basal = starved.y[:, -1].copy()
    stimulated = basal.copy()
    stimulated[rhs.species.index("E")] = 3.12
    stimulated[rhs.species.index("INS")] = 1722.
    signals = {arm: solve(rhs, starting, CLOCK, rtol, dense=True)
               for arm, starting in (("quiescent", basal), ("mitogen", stimulated))}
    parameters = finite.core.nominal_parameters()
    affinity = parameters["PFKP_K_a_F26BP"]
    require(stock[finite.NAMES.index("F26BP")] == 0., "Native regulatory baseline changed")
    volume = laws["DUSP6"]["source_volume_L"]
    require(volume == 5.25e-12, "Unexpected source signaling volume")
    arms = {}
    for arm, signal_name, multiplier in (("quiescent", "quiescent", 0.), ("native_mitogen", "mitogen", 0.),
           ("F26BP_low", "mitogen", .1), ("F26BP_affinity", "mitogen", 1.), ("F26BP_high", "mitogen", 10.)):
        signal = signals[signal_name]
        fields = stock.copy()
        fields[finite.NAMES.index("F26BP")] = multiplier * affinity
        states, audit = finite.funding_simulation(signal, rhs.species, laws, lengths, fields, grade, True,
                                                   minutes=CLOCK, max_minutes=CLOCK[-1])
        profiles = []
        for column, source_state in zip(states.T, signal.y.T):
            concentration = dict(zip(finite.core.STATE_NAMES, map(float, column[:27])))
            rates = finite.core.rates(concentration, parameters)
            births = {}
            for gene, law in laws.items():
                births[gene] = finite.native_birth_rate(float(source_state[rhs.species.index(law["mRNA"])]),
                    float(source_state[rhs.species.index("EIF4E")]), kappa=law["kappa"], Km=law["Km"],
                    source_volume=volume, concentration_unit="nM", clock_unit="source_second", provenance=law["reaction"])
            debit = sum(births[g]*lengths[g] for g in births)*60/volume
            summary = summarize_flux(rates, debit)
            native = finite.finite_rhs(parameters, lambda _: births, volume, lengths, True)(0., column)
            require(math.isclose(summary["ATP_stock_derivative"], native[finite.NAMES.index("ATP")],
                                 abs_tol=1e-15, rel_tol=1e-9), "Native ATP stock derivative differs from flux ledger")
            profiles.append(dict(reactions_M_per_min=rates, ATP_M=concentration["ATP"], flux_M_per_min=summary))
        arms[arm] = dict(F26BP_M=multiplier*affinity, audit=audit, profiles=profiles, finite_states=states.tolist())
    return dict(grade=grade, protocol_sha256=sha(PLAN), sbml_sha256=sha256(xml.encode()).hexdigest(),
                ledger_sha256=ledger_sha, minutes=CLOCK, source_volume_pL=volume*1e12, condition_minutes=2880,
                ATPase_capacity_M_per_min=parameters["ATPase_Vmax"], source_genes=list(laws), pre_audit=pre_audit,
                pre_treatment_stock=stock.tolist(), arms=arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grade", choices=["standard", "tight"])
    arguments = parser.parse_args()
    save(RESULTS/f"paul_glycolytic_ATP_{arguments.grade}.json.gz", run(arguments.grade))
