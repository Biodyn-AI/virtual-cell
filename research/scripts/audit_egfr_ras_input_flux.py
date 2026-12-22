"""Decompose Ras nucleotide exchange and MAPK response in the gefitinib challenge."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import re

import libsbml
import numpy as np

from fit_erk_rna_response import background, solve
from score_flat90_transfer import ROOT, RESULTS, require, save, sha, read_json
from simulate_egfr_kinase_block import DIMERS, OBS, adjusted_rates, audited_constants, protein_weights
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

CLOCKS=[0, 30, 60, 90, 120, 150, 1440]


def stoichiometries(participants):
    # The generated SBML sometimes records two unit reactants for a homodimer.
    amounts = defaultdict(float)
    for participant in participants:
        amounts[participant.getSpecies()] += participant.getStoichiometry()
    return dict(amounts)


def pool_change(left, right, amount):
    """Count moieties on each side using native pool multiplicities, including Ras–Raf dimers."""
    return sum(n*amount.get(s,0) for s,n in right.items())-sum(n*amount.get(s,0) for s,n in left.items())


def exchange_group(carrier):
    if carrier=='RasD':
        return 'basal_exchange'
    if carrier=='RasD_DAG_GRP':
        return 'DAG_RasGRP'
    if carrier.startswith('p') and carrier.endswith('_G2_SOS_RasD'):
        receptor=carrier.split('_')[0].removesuffix('int')
        if receptor.removeprefix('p') in DIMERS.values():
            return 'WT_EGFR'
        if receptor=='pINS':
            return 'insulin_receptor'
        if receptor.startswith('pIIrIr'):
            return 'IGF_receptor'
        return 'other_RTK'
    raise ValueError('Unidentified GDP to GTP exchange route: '+carrier)


def annotate(model, rhs):
    protein, _ = protein_weights(model,rhs.species)
    protein['pEGFR']=protein['surface_pEGFR_dimers']+protein['internal_pEGFR_dimers']
    counts={}
    for marker,observer in [('RasT','Ras'),('ppMEK','MEK')]:
        with OBS.open() as f:
            counts[marker]={r['']:int(float(r[observer])) for r in csv.DictReader(f,delimiter='\t')
                            if marker in r[''].split('_') and int(float(r[observer]))}
        protein[marker]=np.array([counts[marker].get(s,0)*model.getCompartment(model.getSpecies(s).getCompartment()).getSize()
                                  for s in rhs.species])
    reaction_ids=list(rhs.roadrunner.model.getReactionIds())
    routes=defaultdict(list)
    for rx in model.getListOfReactions():
        left=stoichiometries(rx.getListOfReactants())
        right=stoichiometries(rx.getListOfProducts())
        change=pool_change(left,right,counts['RasT'])
        if change>0:
            require(change==1 and len(left)==1,'Unexpected active-Ras source')
            carrier=next(iter(left))
            require('RasD' in carrier.split('_'),'New active Ras without consumed GDP form')
            routes[exchange_group(carrier)].append((rx.getId(),reaction_ids.index(rx.getId())))
    require(sum(map(len,routes.values()))==60 and len(routes)==6, 'Native exchange topology changed')
    basal=routes['basal_exchange']
    require(len(basal)==1,'Expected a single basal exchange reaction')
    formula=libsbml.formulaToL3String(model.getReaction(basal[0][0]).getKineticLaw().getMath())
    match=re.fullmatch(r'(k\d+) \* RasD \* Cytoplasm',formula)
    require(match and model.getParameter(match[1]).getValue()>0,'Unexpected basal exchange law')
    return protein,routes,match[1]


def experiment(xml, medium_insulin, basal_exchange, rtol):
    doc=libsbml.readSBMLFromString(xml)
    model=doc.getModel()
    medium={s:{'E':1.56,'INS':medium_insulin}.get(s,0.) for s in LIGANDS}
    rhs=ConcentrationRHS(xml,medium)
    kinases,_,_=audited_constants(model)
    weights,routes,basal_key=annotate(model,rhs)
    if not basal_exchange:
        rhs.roadrunner[basal_key]=0.
    prepared=solve(rhs,rhs.initial_state,[0,1440],rtol).y[:,-1]
    outcomes={}
    for name,residual in [('untreated',1.),('receptor_calibrated',.3),('complete',0.)]:
        for key,value in adjusted_rates(kinases,list(kinases),residual).items():
            rhs.roadrunner[key]=value
        trajectory=solve(rhs,prepared.copy(),CLOCKS,rtol).y
        pools={s:(w@trajectory).tolist() for s,w in weights.items()}
        flux={group:[] for group in routes}
        for minute,state in zip(CLOCKS,trajectory.T):
            rhs(minute*60,state)
            rates=rhs.roadrunner.model.getReactionRates()
            for group,pairs in routes.items():
                flux[group].append(float(sum(rates[i] for _,i in pairs)))
        total=np.sum(list(flux.values()),axis=0)
        require(np.all(total>0) and np.min(list(flux.values()))>=-1e-22,'Invalid formation flux')
        outcomes[name]=dict(amounts_nM_litre=pools,own_start_folds={s:(np.array(v)/v[0]).tolist() for s,v in pools.items()},
                            ras_gtp_formation_nM_litre_per_second=flux,
                            formation_shares={s:(np.array(v)/total).tolist() for s,v in flux.items()})
    untreated=outcomes['untreated']['amounts_nM_litre']
    for values in outcomes.values():
        values['matched_folds']={s:(np.array(v)/untreated[s]).tolist() for s,v in values['amounts_nM_litre'].items()}
    return dict(medium=medium,basal_exchange=basal_exchange, basal_key=basal_key,rtol=rtol,
                reactions={g:[r for r,_ in pairs] for g,pairs in routes.items()},arms=outcomes)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('condition',choices=['published','published_tight','no_medium_insulin','no_basal_exchange'])
    args=parser.parse_args()
    xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    state=experiment(xml,0. if args.condition=='no_medium_insulin' else 861.,args.condition!='no_basal_exchange',
                     1e-9 if args.condition=='published_tight' else 1e-8)
    state.update(minutes=CLOCKS,plan_sha256=sha(ROOT/'docs/EGFR_TO_RAS_FLUX_PLAN.md'),script_sha256=sha(Path(__file__)))
    if args.condition.startswith('published'):
        grid=read_json(RESULTS/'egfr_receptor_activity_grid.json.gz')
        for name,g in [('untreated','1'),('receptor_calibrated','0.3'),('complete','0')]:
            for protein in ('MYC','ppERK'):
                expected=[grid['models'][g]['protein_folds'][protein][grid['minutes'].index(t)] for t in CLOCKS]
                np.testing.assert_allclose(state['arms'][name]['own_start_folds'][protein],expected,rtol=1e-6,atol=1e-9)
    save(RESULTS/('egfr_ras_flux_'+args.condition+'.json.gz'),state)
