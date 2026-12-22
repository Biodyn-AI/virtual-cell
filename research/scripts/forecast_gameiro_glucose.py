"""Audit complete versus glucose-free baths in the coupled human nine-chain simulator."""
from hashlib import sha256
from math import isfinite

import numpy as np

from fit_erk_rna_response import background, solve
from fit_human_mature_rna_chase import PARENT_SHA
import simulate_ieg_translation_metabolism as finite
from score_flat90_transfer import ROOT, RESULTS, require, save, sha
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

PLAN=ROOT/"docs/GAMEIRO_GLUCOSE_TRANSLATION_PROTOCOL.md"
FREEZE=RESULTS/"gameiro_glucose_nine_chain_forecast.json.gz"
CLOCK=[0,5,15,30,60,120,240,360]
BATHS={"complete":.025,"no_glucose":0.,"low_complete":.0055,"residual":.0001}


def glucose_boundary(initial,names,glucose_M):
    require(isfinite(glucose_M) and glucose_M>=0,"Invalid extracellular glucose concentration")
    ix=names.index("Glucose_media")
    require(ix!=names.index("Glucose") and initial[ix]>0,"Expected separate fresh-medium and intracellular glucose states")
    altered=initial.copy()
    altered[ix]=glucose_M
    return altered


def funded(signal,rhs,laws,lengths,stock,grade):
    # Use the existing finite solver and its positivity/conservation criteria at every accepted step.
    failures={}
    names=[*finite.NAMES[:28],*[g+"_meter" for g in laws]]
    for stop in range(len(CLOCK),1,-1):
        times=CLOCK[:stop]
        try:
            state,diagnostics=finite.funding_simulation(signal,rhs.species,laws,lengths,stock,grade,True,
                                                        minutes=times,max_minutes=CLOCK[-1])
        except (ValueError,FloatingPointError) as exc:
            failures[times[-1]]=str(exc)
            continue
        chains={g:state[names.index(g+"_meter")].tolist() for g in laws}
        residues=sum(np.asarray(chains[g])*lengths[g] for g in laws)
        return dict(minutes=times,stocks_M={g:state[i].tolist() for i,g in enumerate(names[:28])},
                    chain_mol=chains,residues_mol=residues.tolist(),diagnostics=diagnostics,
                    unavailable_horizons=failures)
    raise ValueError("No registered positive funded horizon: "+str(failures))


def run():
    source=background()
    model,_=build_research_profile(source,"flat90-pol2",RESULTS)
    require(sha256(model.encode()).hexdigest()==PARENT_SHA,"Changed RNA profile")
    ledger,ledger_digest=finite.load_reference_ledger()
    laws,_,lengths,initial=finite.funding_inputs(model,ledger,reference_sbml=source,expanded=True)
    ligands={"E":31.2,"INS":1722.}
    rhs=ConcentrationRHS(model,{l:ligands.get(l,0.) for l in LIGANDS})
    by_grade={}
    state_samples={}
    transcripts=[rhs.species.index(v["mRNA"]) for v in laws.values()]
    for grade,rtol in (("standard",1e-9),("tight",1e-11)):
        prep=solve(rhs,rhs.initial_state,[0,1440],rtol).y[:,-1]
        for ligand,dose in ligands.items():
            prep[rhs.species.index(ligand)]=dose
        signal=solve(rhs,prep,CLOCK,rtol,dense=True)
        state_samples[grade]=signal.y
        rates={g:[] for g in laws}
        for t,stocks in zip(signal.t,signal.y.T):
            rhs(t,stocks)
            for gene,law in laws.items():
                rates[gene].append(float(rhs.roadrunner[law["reaction"]])*1e-9)
        arms={}
        for name,concentration in BATHS.items():
            arms[name]=funded(signal,rhs,laws,lengths,glucose_boundary(initial[grade],list(finite.NAMES),concentration),grade)
            print(grade,name,arms[name]["minutes"][-1],arms[name]["unavailable_horizons"],flush=True)
        by_grade[grade]=dict(arms=arms,shared_RNA_nM={g:signal.y[i].tolist() for g,i in zip(laws,transcripts)},
            shared_gross_birth_mol_s=rates,requested_birth_per_RNA={g:(np.asarray(rates[g])/signal.y[i]).tolist()
            for g,i in zip(laws,transcripts)})
    precision={"signaling":finite.energy.scaled(np,state_samples["standard"],state_samples["tight"],1e-9)}
    active=by_grade["tight"]["arms"]
    supported={}
    for name,arm in active.items():
        earlier=by_grade["standard"]["arms"][name]
        # A positivity failure in either grade prevents reporting the later clock as funded.
        length=min(len(earlier["minutes"]),len(arm["minutes"]))
        supported[name]=CLOCK[:length]
        for field,floor in (("stocks_M",1e-10),("chain_mol",1e-26)):
            a,b=(np.asarray(list(x[field].values()))[:,:length] for x in (earlier,arm))
            precision[name+"_"+field]=finite.energy.scaled(np,a,b,floor)
    require(max(precision.values())<=1,"Paired signaling/metabolic precision failed: "+str(precision))
    # Native requested birth and mRNA receive the same signaling history for all four glucose boundaries.
    return dict(plan_sha256=sha(PLAN),script_sha256=sha(ROOT/"scripts/forecast_gameiro_glucose.py"),
                sbml_sha256=PARENT_SHA,ledger_sha256=ledger_digest,genes=list(laws),clock_minutes=CLOCK,
                ligands_nM=ligands,conditioning_minutes=1440,baths_M=BATHS,chain_lengths=lengths,precision=precision,
                jointly_funded_minutes=supported,
                requested_contrasts_log2={g:dict(RNA=0.,gross_birth=0.,birth_per_RNA=0.) for g in laws},
                simulated=by_grade)


if __name__=="__main__":
    save(FREEZE,run())
