"""Challenge upstream signal responsiveness with an independently measured starved-cell DUSP6 stock."""
import argparse
from pathlib import Path

import libsbml
import numpy as np

from audit_egfr_ras_input_flux import annotate
from check_dusp6_protein_baseline import FORMS
from fit_erk_rna_response import background,solve
from forecast_acute_egfr_erk import CLOCKS,half_crossing,response_scale
from score_acute_egfr_erk import ASSAY,score_curve
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha
from simulate_egfr_kinase_block import ROSTER,adjusted_rates,audited_constants
from vhcell.preincubation import add_ligand_bolus
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

MEASUREMENT=RESULTS/'dusp6_protein_baseline_comparison.json'
PLAN=ROOT/'docs/DUSP6_ACUTE_STOCK_PROTOCOL.md'


def assign_free_stock(state,forms,target_copies,copies_per_nM):
    require(np.isfinite(target_copies) and target_copies>0 and np.isfinite(copies_per_nM) and
            copies_per_nM>0 and len(forms)==len(set(forms))==3,'Invalid pool identity or calibration')
    changed=np.array(state,dtype=float,copy=True)
    bound=sum(changed[i] for i in forms[1:])
    require(target_copies/copies_per_nM>=bound,'Existing bound MKP3 exceeds target stock')
    changed[forms[0]]=target_copies/copies_per_nM-bound
    return changed


def experiment(study,tolerance):
    observations=read_json(MEASUREMENT)
    measurement=float(observations['comparison']['observed_copies_per_cell'])
    avogadro=float(observations['comparison']['model_Avogadro_per_mol'])
    xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    doc=libsbml.readSBMLFromString(xml)
    model=doc.getModel()
    initial_medium={'E':3.12,'INS':1722.} if study=='Kleiman' else {}
    rhs=ConcentrationRHS(xml,{g:initial_medium.get(g,0.) for g in LIGANDS})
    kinases,_,_=audited_constants(model)
    weights,_,_=annotate(model,rhs)
    compartment={model.getSpecies(g).getCompartment() for g in FORMS}
    require(compartment=={'Cytoplasm'},'Unexpected MKP3 forms or compartments')
    factor=model.getCompartment('Cytoplasm').getSize()*1e-9*avogadro
    indices=[rhs.species.index(g) for g in FORMS]
    prepared=rhs.initial_state.copy()
    if study=='Kleiman':
        prepared=solve(rhs,prepared,[0,1440],tolerance).y[:,-1].copy()
        for g in LIGANDS:
            prepared[rhs.species.index(g)]=0.
    prepared=solve(rhs,prepared,[0,1440 if study=='Kleiman' else 2880],tolerance).y[:,-1]
    genes=list(read_json(ROSTER)['target_ids'])
    rows=[rhs.species.index('m_'+g) for g in genes]
    arms={}
    for fraction in ([None,.25,.5,1.] if tolerance==1e-8 else [1.]):
        for key,value in kinases.items():
            rhs.roadrunner[key]=value
        try:
            state=prepared if fraction is None else assign_free_stock(prepared,indices,measurement*fraction,factor)
        except ValueError as problem:
            if str(problem)!='Existing bound MKP3 exceeds target stock':
                raise
            arms[str(fraction)]=dict(infeasible=str(problem))
            continue
        tag='native' if fraction is None else str(fraction)
        evidence=dict(initial_MKP3_copies={g:float(state[i]*factor) for g,i in zip(FORMS,indices)})
        stimulated=add_ligand_bolus(rhs.species,state,'E',15.6 if study=='Kleiman' else 3.12)
        if study=='Kleiman':
            activation=solve(rhs,stimulated,[0,10],tolerance).y[:,-1]
            for key,value in adjusted_rates(kinases,list(kinases),0.).items():
                rhs.roadrunner[key]=value
            post=solve(rhs,activation,CLOCKS/60.,tolerance).y
            scores={}
            for marker,channel in [('pEGFR','EGFR_pY1173'),('ppERK','ERK_pT202_Y204')]:
                pre=float(weights[marker]@state)
                amounts=weights[marker]@post
                curve=response_scale(amounts,pre)
                scores[marker]=score_curve(CLOCKS,amounts,pre,read_json(ASSAY)['assays'][channel]['primary'])
                scores[marker].update(half_response_seconds=half_crossing(CLOCKS,curve),pre_egf_pool_nM_litre=pre,
                                      inhibitor_start_pool_nM_litre=float(amounts[0]))
            evidence.update(scores=scores)
        else:
            clocks=[0,30,90,180]
            post=solve(rhs,stimulated,clocks,tolerance).y
            folds=post[rows]/state[rows,None]
            if fraction is None:
                primary=read_json(RESULTS/'pol2_transient_carrera.json.gz')['genes']
                np.testing.assert_allclose(folds,[primary[g]['mature_fold'] for g in genes],atol=1e-7,rtol=1e-6)
            evidence.update(minutes=clocks,rna_log2=dict(zip(genes,np.log2(folds).tolist())),
                            ppERK_amount_nM_litre=(weights['ppERK']@post).tolist())
        arms[tag]=evidence
    return dict(assay=study,rtol=tolerance,measured_pool_copies=measurement,original_pool_copies=float(sum(prepared[indices])*factor),
                arms=arms,plan_sha256=sha(PLAN),measurement_sha256=sha(MEASUREMENT),script_sha256=sha(Path(__file__)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study',choices=['Kleiman','Carrera'])
    cli.add_argument('--tight',action='store_true')
    args=cli.parse_args()
    name=args.study.lower()+('_tight' if args.tight else '')
    save(RESULTS/('dusp6_acute_stock_'+name+'.json.gz'),experiment(args.study,1e-9 if args.tight else 1e-8))
