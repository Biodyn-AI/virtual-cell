"""Simulate receptor-calibrated MCF10A RNA responses and finite nine-chain translation during gefitinib exposure."""
import argparse
from hashlib import sha256
from pathlib import Path

import libsbml
import numpy as np

import simulate_ieg_translation_metabolism as finite
from fit_erk_rna_response import background,solve
from freeze_lincs_drug_dose import dose_fraction
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from simulate_egfr_kinase_block import ROSTER,adjusted_rates,audited_constants,protein_weights
from vhcell.ieg_translation_demand import integrate_births
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

FREEZE=RESULTS/'lincs_gefitinib_dose_forecast.json.gz'


def validate_exposure(doses,minutes):
    require(len(doses)>0 and len(set(doses))==len(doses) and np.isfinite(doses).all() and min(doses)>=0,
            'Use unique, nonnegative gefitinib doses in micromolar')
    require(len(minutes)>=2 and minutes[0]==0 and np.isfinite(minutes).all() and np.all(np.diff(minutes)>0) and minutes[-1]<=1440,
            'Use increasing post-intervention minutes from zero through 24 hours of finite funding')


def restart_ledger(prepared):
    require(prepared.shape==(37,) and np.isfinite(prepared).all() and prepared.min()>=0,'Invalid prepared nine-chain state')
    # The shared solver expands one counter to nine. Retain PPi and the 27 chemical stocks on drug addition.
    return np.r_[prepared[:28],0.]


def mix_arms(untreated,blocked,fraction):
    require(0<=fraction<=1 and untreated.shape==blocked.shape,'Invalid cell mixture')
    return untreated*(1.-fraction)+blocked*fraction


def funded(signal,species,laws,lengths,initial,grade,minutes,*,chain_costs=None,bounded_numeric_jacobian=False,
           maximum_minutes=1440., parameters=None, stop_at_ntp_reserve=False, positive_stock=None,
           stop_at_atp_reserve=False):
    states,audit=finite.funding_simulation(signal,species,laws,lengths,initial,grade,True,minutes=minutes,max_minutes=maximum_minutes,
                                           chain_costs=chain_costs,bounded_numeric_jacobian=bounded_numeric_jacobian,
                                           parameters=parameters, stop_at_ntp_reserve=stop_at_ntp_reserve,
                                           positive_stock=positive_stock, stop_at_atp_reserve=stop_at_atp_reserve)
    output_seconds = np.asarray(audit.get("metabolic_minutes", minutes))*60
    # A closed nucleotide pool can limit the accounting interval before the expression solve ends.
    quadrature_seconds = np.union1d(output_seconds, [signal.sol.ts[-1]])
    meters=integrate_births(signal.sol,species,laws,quadrature_seconds,6)
    discrepancies={}
    for i,g in enumerate(lengths):
        expected=meters[g][1:len(output_seconds)]
        require(np.all(expected>0),'Cannot compare a nonpositive gross chain flux')
        discrepancies[g]=float(np.max(abs(states[28+i,1:]/expected-1)))
    require(max(discrepancies.values())<5e-5,'Chain meters disagree with independent native-rate quadrature')
    audit['max_meter_relative_error']=discrepancies
    return states,audit


def simulate(doses,minutes,grade):
    validate_exposure(doses,minutes)
    require(sha(FREEZE)=='4361a40815ba86bba1e6cc740c8ffa794ef6f8c072e5c89361363ef31391d747','Dose calibration changed')
    design=read_json(FREEZE)
    base=background();xml,_=build_research_profile(base,'flat90-pol2',RESULTS)
    ledger,ledger_sha=finite.load_reference_ledger()
    laws,references,lengths,initials=finite.funding_inputs(xml,ledger,reference_sbml=base,expanded=True)
    document=libsbml.readSBMLFromString(xml)
    model=document.getModel()
    kinases,_,_=audited_constants(model)
    rhs=ConcentrationRHS(xml,{s:{'E':1.56,'INS':861.}.get(s,0.) for s in LIGANDS})
    genes=[*read_json(ROSTER)['target_ids'],'MYC']
    indices=[rhs.species.index('m_'+g) for g in genes]
    weights,_=protein_weights(model,rhs.species)
    tolerance={'standard':1e-8,'tight':1e-9}[grade]
    prep=solve(rhs,rhs.initial_state,[0,1440],tolerance,dense=True)
    prep_states,prep_audit=funded(prep,rhs.species,laws,lengths,initials[grade],grade,[0,1440])
    prepared=prep.y[:,-1]
    initial_finite=restart_ledger(prep_states[:,-1])
    arms={}
    for arm,residual in [('vehicle',1.),('complete_block',0.)]:
        for key,v in adjusted_rates(kinases,list(kinases),residual).items():
            rhs.roadrunner[key]=v
        trajectory=solve(rhs,prepared,minutes,tolerance,dense=True)
        states,audit=funded(trajectory,rhs.species,laws,lengths,initial_finite,grade,minutes)
        amounts=trajectory.y[indices]
        require(amounts.min()>0,'Nonpositive RNA stock')
        arms[arm]=dict(rna=amounts,proteins={m:w@trajectory.y for m,w in weights.items()},chemistry=states,audit=audit)
    vehicle,block=arms.values()
    outputs={}
    names=[*finite.NAMES[:28],*[g+'_meter' for g in lengths]]
    for dose in doses:
        frac=dose_fraction(dose,.5,design['reference_fraction'])
        stocks=mix_arms(vehicle['chemistry'],block['chemistry'],frac)
        relative=np.log2(mix_arms(vehicle['rna'],block['rna'],frac)/vehicle['rna'])
        proteins={m:(mix_arms(v,block['proteins'][m],frac)/v).tolist() for m,v in vehicle['proteins'].items()}
        costs={g:{k:(stocks[28+i]*n).tolist() for k,n in references[g]['per_chain'].items()} for i,g in enumerate(lengths)}
        outputs[str(dose)]=dict(blocked_fraction=frac,rna_log2_vs_vehicle=dict(zip(genes,relative.tolist())),
                                protein_fold_vs_vehicle=proteins,metabolic_states=stocks.T.tolist(),chain_cost_mol=costs)
    return dict(minutes=list(minutes),doses_uM=list(doses),solver_grade=grade,conditioning_minutes=1440,
                conditioning_ligands_nM={'EGF':1.56,'insulin':861.},source_sha256=sha(FREEZE),
                sbml_sha256=sha256(xml.encode()).hexdigest(),translation_ledger_sha256=ledger_sha,script_sha256=sha(Path(__file__)),
                state_names=names,units=['M']*28+['mol']*9,prepared_states=prep_states[:,-1].tolist(),
                diagnostics={'conditioning':prep_audit,**{s:v['audit'] for s,v in arms.items()}},dose_response=outputs)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--dose-um',type=float,nargs='+',required=True)
    cli.add_argument('--minutes',type=float,nargs='+',default=[0.,180.,1440.])
    cli.add_argument('--grade',choices=['standard','tight'],default='standard')
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    save(args.output,simulate(args.dose_um,args.minutes,args.grade))
