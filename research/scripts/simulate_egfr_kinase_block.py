"""Predict growing MCF10A responses to partial or complete loss of WT-EGFR dimer kinase activity."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median
import re

import libsbml
import numpy as np

from fit_erk_rna_response import background, solve
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha
from vhcell.myc_protein_kinetics import apply_myc_protein_kinetics_sbml
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

# WT EGFR is E1. The native dimers with EGFRvIII alone have different reaction identities.
DIMERS={1:'EE1E2',2:'EE1Ev3',3:'EE1E1',4:'EE1EE1',5:'EE1E3',6:'EE1HE3',
        7:'EE1E4',8:'EE1HE4',11:'E1HE3',16:'E1HE4'}
PROTOCOL=ROOT/'docs/EGFR_KINASE_BLOCK_PROTOCOL.md'
ROSTER=RESULTS/'flat90_gupta_stock_freeze.json'
OBS=ROOT/'data/sparced/input_files/Observables.txt'
TIMES=sorted(set(range(0,45*60+1,180))|{30,60,90,120,150})
FREEZE=RESULTS/'egfr_kinase_block_gse23135_forecast.json.gz'


def adjusted_rates(baseline, targets, retention):
    if (not isfinite(retention) or not 0<=retention<=1 or len(targets)!=len(set(targets)) or
        any(k not in baseline for k in targets)):
        raise ValueError('Invalid kinase inhibition selection or residual activity')
    return {k:v*retention if k in targets else v for k,v in baseline.items()}


def sample_probe_curve(records, cutoff, complete):
    if not records:
        return [None]*16
    length=len(records[0][0])
    if any(len(y)!=length or len(p)!=length for y,p in records):
        raise ValueError('Inconsistent RNA probe clocks')
    usable=[(y,p) for y,p in records if p[0]<cutoff and (not complete or max(p)<cutoff)]
    out=[]
    for i in range(length):
        differences=[y[i]-y[0] for y,p in usable if p[i]<cutoff]
        out.append(median(differences) if differences else None)
    return out


def audited_constants(model):
    kinases={}
    narrow=[]
    details={}
    laws={r.getId():libsbml.formulaToL3String(r.getKineticLaw().getMath()) for r in model.getListOfReactions()}
    for i,stem in DIMERS.items():
        for block,suffix in [(1,''),(7,'int')]:
            name=f'vRP{block}_{i}'
            substrate=stem+suffix
            reaction=model.getReaction(name)
            match=re.fullmatch(r'(k\d+) \* '+substrate+r' \* Cytoplasm',laws[name])
            require(match and reaction.getNumReactants()==reaction.getNumProducts()==1 and
                    reaction.getReactant(0).getSpecies()==substrate and
                    reaction.getProduct(0).getSpecies()=='p'+substrate,'Unexpected EGFR phosphorylation topology')
            key=match[1]
            require(key not in kinases and sum(bool(re.search(r'\b'+key+r'\b',law)) for law in laws.values())==1,
                    'Kinase constant shared with another reaction')
            kinases[key]=model.getParameter(key).getValue()
            require(kinases[key]>0 and isfinite(kinases[key]),'Invalid basal kinase rate')
            details[key]=dict(reaction=name,substrate=substrate,product='p'+substrate,baseline=kinases[key])
            if i in (3,4):
                narrow.append(key)
    return kinases,narrow,details


def protein_weights(model, species):
    # Convert concentrations in distinct compartments to amounts before summing a protein pool.
    positions={s:i for i,s in enumerate(species)}
    weights={k:np.zeros(len(species)) for k in ('MYC','ppERK','surface_pEGFR_dimers','internal_pEGFR_dimers')}
    selected={k:{} for k in weights}
    with OBS.open() as stream:
        for row in csv.DictReader(stream,delimiter='\t'):
            name=row['']
            if name not in positions:
                continue
            tokens=set(name.split('_'))
            marked={'MYC':int(float(row['Myc'])),
                    'ppERK':int(float(row['ERK'])) if any(t.startswith('ppERK') for t in tokens) else 0}
            for group,suffix in [('surface_pEGFR_dimers',''),('internal_pEGFR_dimers','int')]:
                marked[group]=int(float(row['E1'])) if tokens.intersection({'p'+s+suffix for s in DIMERS.values()}) else 0
            for group,quantity in marked.items():
                if quantity:
                    vol=model.getCompartment(model.getSpecies(name).getCompartment()).getSize()
                    weights[group][positions[name]]=quantity*vol
                    selected[group][name]=quantity
    require(selected['MYC']=={'cMyc':1} and all(selected.values()), 'Protein observable coverage changed')
    return weights,selected


def experiment(xml, conditioning, scenario, tolerance):
    source=apply_myc_protein_kinetics_sbml(xml,scenario)
    document=libsbml.readSBMLFromString(source)
    model=document.getModel()
    rates,narrow,details=audited_constants(model)
    medium={k:{'E':1.56,'INS':861.}.get(k,0.) for k in LIGANDS}
    rhs=ConcentrationRHS(source,medium)
    prepared=solve(rhs,rhs.initial_state,[0,conditioning*60],tolerance).y[:,-1]
    weights,contributors=protein_weights(model,rhs.species)
    genes=read_json(ROSTER)['target_ids']
    index={g:rhs.species.index('m_'+g) for g in genes}
    specs={'untreated':(1.,list(rates)),'partial':(.1,list(rates))}
    if conditioning==24 and scenario=='current' and tolerance==1e-8:
        specs.update(complete=(0.,list(rates)),half=(.5,list(rates)),homodimers=(.1,narrow))
    arms={}
    for arm,(retention,subset) in specs.items():
        for key,new in adjusted_rates(rates,subset,retention).items():
            rhs.roadrunner[key]=new
        states=solve(rhs,prepared.copy(),TIMES,tolerance).y
        rna={g:np.log2(states[i]/prepared[i]).tolist() for g,i in index.items()}
        proteins={g:(w@states/(w@prepared)).tolist() for g,w in weights.items()}
        require(all(np.isfinite(row).all() for row in (*rna.values(),*proteins.values())), 'Nonfinite fold')
        arms[arm]=dict(retention=retention,affected=subset,rna_log2=rna,protein_folds=proteins,
                       ligands_nM={k:states[rhs.species.index(k)].tolist() for k in ('E','INS')})
    return dict(conditioning_h=conditioning,protein_scenario=scenario,tolerance=tolerance,minutes=TIMES,
                model_sha256=sha256(source.encode()).hexdigest(),kinase_rates=details,
                protein_contributors=contributors,medium_nM=medium,arms=arms)


def freeze(directory):
    paths={(h,s,t):directory/f'forecast-{h}-{s}-{t:g}.json.gz' for h,s,t in
           [(12,'current',1e-8),(24,'current',1e-8),(48,'current',1e-8),
            (24,'current',1e-9),(24,'turnover_balanced',1e-8)]}
    runs={}
    for key,path in paths.items():
        with gzip.open(path,'rt') as stream:
            record=json.load(stream)
        require((record['conditioning_h'],record['protein_scenario'],record['tolerance'])==key and
                record['minutes']==TIMES,'Forecast conditioning or sample clocks differ')
        runs[path.name]=record
    standard=runs[paths[24,'current',1e-8].name]['arms']['partial']
    tighter=runs[paths[24,'current',1e-9].name]['arms']['partial']
    difference={k:max(np.max(np.abs(np.array(v)-tighter[k][g])) for g,v in standard[k].items())
                for k in ('rna_log2','protein_folds')}
    require(max(difference.values())<1.e-4,'Inhibitor forecasts disagree between solver tolerances')
    return dict(series='GSE23135',minutes=TIMES,runs=runs,tolerance_max_abs_difference=difference,
                sources_sha256={p.name:sha(p) for p in (PROTOCOL,ROSTER,OBS,Path(__file__))},
                run_sha256={p.name:sha(p) for p in paths.values()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    run=sub.add_parser('simulate')
    run.add_argument('directory',type=Path)
    run.add_argument('--conditioning-hours',type=int,choices=(12,24,48),default=24)
    run.add_argument('--myc-turnover',choices=('current','turnover_balanced'),default='current')
    run.add_argument('--rtol',choices=(1e-8,1e-9),type=float,default=1e-8)
    check=sub.add_parser('freeze')
    check.add_argument('directory',type=Path)
    args=parser.parse_args()
    if args.action=='simulate':
        xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
        record=experiment(xml,args.conditioning_hours,args.myc_turnover,args.rtol)
        save(args.directory/f'forecast-{args.conditioning_hours}-{args.myc_turnover}-{args.rtol:g}.json.gz',record)
    else:
        save(FREEZE,freeze(args.directory))
