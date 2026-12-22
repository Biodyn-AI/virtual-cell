"""Bound the physical ERK and death-receptor stock contrasts using measured constituent folds."""
import argparse
import csv
from io import StringIO
from math import log2
from pathlib import Path

import numpy as np

from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha

FAMILIES={'ERK':('MAPK1','MAPK3'),'R':('TNFRSF10A','TNFRSF10B')}
FORECAST=RESULTS/'tgfb_boston_protein_family_forecasts.json.gz'
PLAN=ROOT/'docs/TGFB_BOSTON_FAMILY_BOUNDS.md'


def family_bounds(profiles):
    rows=np.array(list(profiles.values()))
    require(rows.shape==(2,3) and np.isfinite(rows).all(),'Both protein constituents and three replicates are required')
    lower=rows.min(axis=0)
    upper=rows.max(axis=0)
    return dict(within_plex_bounds=np.column_stack((lower,upper)).tolist(),average_bounds=[lower.mean(),upper.mean()])


def outside(prediction,bounds):
    return max(bounds[0]-prediction,prediction-bounds[1],0.)


def forecast():
    from forecast_tgfb_emt_protein import SHARED
    from simulate_egfr_kinase_block import OBS
    from simulate_mcf10a_tgfb_response import simulate
    from vhcell.ieg_protein import read_observables
    require({tuple(sorted(s)) for s in SHARED.values() if len(s)==2}=={tuple(sorted(s)) for s in FAMILIES.values()},
            'Changed native translation ownership')
    def weights(model,species):
        table=list(csv.DictReader(StringIO(read_observables(OBS)),delimiter='\t'))
        volumes={s:model.getCompartment(model.getSpecies(s).getCompartment()).getSize() for s in species}
        result={}
        for family in FAMILIES:
            member={r['']:float(r[family]) for r in table if float(r[family])>0}
            require(set(member)<=set(species),'Shared protein lost a molecular form')
            result[family]=np.array([member.get(s,0)*volumes[s] for s in species])
        return result
    arms={}
    for variant in ('direct','delayed'):
        base=read_json(RESULTS/f'tgfb_nine_finite_{variant}_tight.json.gz')
        full=simulate([400.],base['minutes'],variant,'tight',extra_protein_weights=weights)
        treatment,control=[full['arms'][k] for k in ('400.0','0.0')]
        for label in ('400.0','0.0'):
            require(full['arms'][label]['metabolic_states']==base['arms'][label]['metabolic_states'],'Changed physical resources')
            require(full['arms'][label]['protein_nmol']['MYC']==base['arms'][label]['protein_nmol']['MYC'],'Changed original full cell')
        arms[variant]={h:{f:log2(treatment['protein_nmol'][f][base['minutes'].index(h*60)]/
                                  control['protein_nmol'][f][base['minutes'].index(h*60)]) for f in FAMILIES} for h in (4,24)}
    return dict(arms=arms,enrollment_sha256=sha(PLAN),source_rosters=FAMILIES,controller_sha256=sha(Path(__file__)))


def score(directory,seal):
    from score_tgfb_emt_protein import parsed_wcp,raw_wcp,aligned_log_intensities,GENES
    prior=RESULTS/'tgfb_boston_wcp_without_MYC_transfer.json.gz'
    preregistered=read_json(FORECAST)
    require(sha(FORECAST)==seal and preregistered['enrollment_sha256']==sha(PLAN),'Family model is not sealed')
    identity=read_json(prior)['channel_reconstruction']
    require(identity['verified'],'Raw specimen mapping not certified')
    author=parsed_wcp(directory/'WCP-companion.xlsx',{'MYC'})[0]
    raw=aligned_log_intensities(raw_wcp(directory/'proteinGroups_XX.txt',{'MYC'})[0],identity)
    included=set(GENES)|set(g for genes in FAMILIES.values() for g in genes)
    centre=np.nanmedian(np.array([v for g,v in raw.items() if g not in included]),axis=0)
    normalized={g:v-centre for g,v in raw.items()}
    output={}
    for hour,t in [(4,1),(24,2)]:
        output[hour]={}
        for family,genes in FAMILIES.items():
            output[hour][family]={}
            for name,assay in [('author',author),('corrected_TMT_log2',raw),('median_centered',normalized)]:
                profiles={g:(assay[g][:,t]-assay[g][:,0]).tolist() for g in genes if g in assay and np.isfinite(assay[g][:,[0,t]]).all()}
                if len(profiles)!=2:
                    output[hour][family][name]=dict(eligible=False,measurable_symbols=sorted(profiles))
                    continue
                b=family_bounds(profiles)
                predictions={k:r[str(hour)][family] for k,r in preregistered['arms'].items()}
                predictions['constant']=0.
                output[hour][family][name]=dict(eligible=True,constituents=profiles,**b,predicted=predictions,
                    log2_distance_outside={k:outside(v,b['average_bounds']) for k,v in predictions.items()})
    return dict(hours=output,registered_sha256=seal,raw_channel_receipt_sha256=sha(prior),scorer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['forecast','score'])
    parser.add_argument('--source',type=Path)
    parser.add_argument('--seal')
    args=parser.parse_args()
    path=FORECAST if args.mode=='forecast' else RESULTS/'tgfb_boston_protein_family_bounds.json.gz'
    save(path,forecast() if args.mode=='forecast' else score(args.source,args.seal))
    print(sha(path))
