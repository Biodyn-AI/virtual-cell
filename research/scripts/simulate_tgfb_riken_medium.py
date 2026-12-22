"""Simulate the 14-day RIKEN high-dose TGFβ comparison with daily growth-medium renewal."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import libsbml
import numpy as np
from scipy.integrate import OdeSolution, solve_ivp

from calibrate_mcf10a_ndpk import calibrated_parameters
from fit_erk_rna_response import solve
from score_flat90_transfer import RESULTS, require, save, sha
from simulate_egfr_kinase_block import protein_weights
from simulate_mcf10a_gefitinib import finite, funded, restart_ledger
from simulate_tgfb_six_day_native import DRIVER, EMT_DRIVER, native_model, riken_exposure, simulation_clocks
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import BoundedSparseJacobian, ConcentrationRHS

DAY = 86400
FRESH = {g:{"E":1.56,"INS":138.}.get(g,0.) for g in (*LIGANDS, "L")}
PLAN = RESULTS.parent/"docs/TGFB_RIKEN_MEDIUM_PLAN.md"


def exchange(species, state):
    """Replace only soluble free extracellular signaling stocks at a medium change."""
    require(len(species)==len(state) and all(g in species for g in FRESH),"Free extracellular ligand missing")
    fresh = np.array(state, dtype=float, copy=True)
    for gene, level in FRESH.items():
        fresh[species.index(gene)] = level
    return fresh


def daily_signal(cell, prepared, days, tolerance):
    current = np.array(prepared,copy=True)
    exchanges, knots, interpolants = [], [0.], []
    require(days>=1,"At least one day is required")
    # RoadRunner's time appears explicitly in the MYC reaction. The BDF t_span
    # therefore advances in absolute seconds even though the medium is replaced.
    jac = BoundedSparseJacobian(cell)
    for day in range(days):
        exchanges.append(dict(day=day,pre_nM={g:float(current[cell.species.index(g)]) for g in FRESH}))
        current = exchange(cell.species,current)
        response = solve_ivp(cell,(day*DAY,(day+1)*DAY),current,method="BDF",jac=jac,
                             rtol=tolerance,atol=1e-14,dense_output=True,t_eval=[(day+1)*DAY])
        require(response.success and response.t[-1]==(day+1)*DAY and np.isfinite(response.y).all(),"Incomplete day of signaling")
        knots.extend(response.sol.ts[1:])
        interpolants.extend(response.sol.interpolants)
        current=response.y[:,-1]
    # Dense sampling at an exact exchange reports the left limit. Only the free
    # ligands jump; the intracellular inputs to translation quadrature are continuous.
    return SimpleNamespace(sol=OdeSolution(np.asarray(knots),interpolants)),exchanges


def simulate(grade):
    base,xml,births,roster=native_model("consensus",myc_emt=True)
    doc=libsbml.readSBMLFromString(xml)
    extracellular={s.getId() for s in doc.getModel().getListOfSpecies() if s.getCompartment()=="Extracellular"}
    require(extracellular==set(FRESH),"Medium must cover exactly the free extracellular SBML species")
    cell=ConcentrationRHS(xml,FRESH)
    proteins,_=protein_weights(doc.getModel(),cell.species)
    ledger,ledger_hash=finite.load_reference_ledger()
    laws,refs,lengths,initial=finite.funding_inputs(xml,ledger,reference_sbml=base,expanded=True)
    parameters,activity=calibrated_parameters(100000,laws["DUSP6"]["source_volume_L"])
    tolerance=1e-9 if grade=="tight" else 1e-8
    conditioned=solve(cell,cell.initial_state,[0,1440],tolerance,dense=True)
    preparation,prep_audit=funded(conditioned,cell.species,laws,lengths,initial[grade],grade,[0,1440],
                                 parameters=parameters,bounded_numeric_jacobian=True)
    clocks=simulation_clocks(14)
    gate=riken_exposure(200)
    require(gate==1. and all(riken_exposure(d)==gate for d in (400,800)),"High doses must share the saturated gate")
    arms={}
    for arm in (0,1):
        cell.roadrunner[DRIVER]=arm*gate
        cell.roadrunner[EMT_DRIVER]=arm*gate
        signal,exchanges=daily_signal(cell,conditioned.y[:,-1],14,tolerance)
        # Integrating the complete metabolic trace once carries all nine birth
        # counters and every nucleotide stock across the signaling medium changes.
        stocks,diagnostics=funded(signal,cell.species,laws,lengths,restart_ledger(preparation[:,-1]),grade,clocks,
                                  parameters=parameters,maximum_minutes=clocks[-1],stop_at_ntp_reserve=True)
        sampled=signal.sol(np.array(clocks)*60)
        rna={g:sampled[cell.species.index("m_"+g)].tolist() for g in roster}
        require(min(min(y) for y in rna.values())>0,"Nonpositive RNA stock")
        arms[str(arm)]=dict(rna_nM=rna,protein_nmol={g:(w@sampled).tolist() for g,w in proteins.items()},
                            free_ligand_before_exchanges=exchanges,
                            harvest_free_nM={g:float(sampled[cell.species.index(g),-1]) for g in FRESH},
                            metabolic_states=stocks.T.tolist(),audit=diagnostics)
    relative={g:np.log2(np.asarray(arms["1"]["rna_nM"][g])/arms["0"]["rna_nM"][g]).tolist() for g in roster}
    return dict(grade=grade,minutes=clocks,arms=arms,rna_log2=relative,medium_nM=FRESH,preparation_minutes=1440,
                state_names=[*finite.NAMES[:28],*[g+"_meter" for g in lengths]],native_births=births,
                chain_costs={g:r["per_chain"] for g,r in refs.items()},RIKEN_pM=[200,400,800],gate=gate,ndpk=activity,
                preparation_audit=prep_audit,ledger_sha256=ledger_hash,plan_sha256=sha(PLAN),code_sha256=sha(Path(__file__)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grade",choices=("standard","tight"),required=True)
    args=parser.parse_args()
    save(RESULTS/f"tgfb_riken_renewed_medium_{args.grade}.json.gz",simulate(args.grade))
