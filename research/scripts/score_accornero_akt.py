"""Release and score only quantitatively sealed S473/total AKT projections on Figure 1B."""
import argparse
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from forecast_accornero_akt import PLAN
from score_flat90_transfer import RESULTS,read_json,require,save,sha
from score_hgf_erk_figure import CENTERS,IMAGE_SHA,TIMES,lane_signal,ligand_contrasts

WINDOWS={'phospho':((1118,1154),((1101,1113),(1156,1168))),
         'total':((1204,1247),((1190,1202),(1249,1263)))}
LOCK=RESULTS/'accornero_akt_source_forecast_freeze.json'
SCORE=RESULTS/'accornero_akt_s473_transfer.json'


def freeze(image_path):
    require(sha(image_path)==IMAGE_SHA,'Changed original antibody figure')
    paths=[RESULTS/f'accornero_akt_{grade}.json.gz' for grade in ('standard','tight')]
    standard,tight=map(read_json,paths)
    fixed=['source_ledger','source_verification','sbml_sha256','fit_sha256','plan_sha256','scorer_sha256',
           'minutes','withdrawal_hours','nominal_ng_ml','fit_fraction']
    require(all(standard[k]==tight[k] for k in fixed) and tight['minutes']==[0,*TIMES]
            and tight['plan_sha256']==sha(PLAN),'Inconsistent forecast enrollment')
    maximum=0.
    for arm,v in tight['whole_cell_AKT_nmol'].items():
        for key,values in v.items():
            counterpart=standard['whole_cell_AKT_nmol'][arm][key]
            maximum=max(maximum,max(abs(a-b)/max(abs(b),1e-25) for a,b in zip(counterpart,values)))
    require(isfinite(maximum) and maximum<=1e-3,'Unconverged AKT fractions')
    return dict(forecasts={p.name:sha(p) for p in paths},image_sha256=IMAGE_SHA,plan_sha256=sha(PLAN),
                scorer_sha256=sha(Path(__file__)),vertical_windows=WINDOWS,lane_centers=CENTERS,
                maximum_relative_species_group_error=maximum,sbml_sha256=tight['sbml_sha256'])


def interval_errors(observed,bounds):
    gap={t:max(lo-observed[t],observed[t]-hi,0.) for t,(lo,hi) in bounds.items()}
    return dict(inside=sum(v==0 for v in gap.values()),by_minute=gap,mean_distance=mean(gap.values()))


def extract_akt(image,width,dx,margin,metric):
    lanes={};receipts={}
    for ligand,centers in CENTERS.items():
        lanes[ligand]={};receipts[ligand]={}
        for t,x in zip(TIMES,centers):
            receipts[ligand][t]={k:lane_signal(image,x+dx,width,(y0+margin,y1-margin),bg,metric)
                                 for k,((y0,y1),bg) in WINDOWS.items()}
            lanes[ligand][t]={k:r['integrated_signal'] for k,r in receipts[ligand][t].items()}
    return ligand_contrasts(lanes),receipts


def measure(image_path,lock_sha):
    require(lock_sha and sha(LOCK)==lock_sha,'Unsigned AKT study release')
    # JSON serializes Python tuples as lists. Compare the saved enrollment by
    # its deterministic serialization so physical coordinates and types round-trip.
    import json
    require(read_json(LOCK)==json.loads(json.dumps(freeze(image_path))),'Forecast or physical source changed')
    with Image.open(image_path) as jpg:
        require(jpg.size==(724,2081),'Unexpected original dimensions')
        image=np.asarray(jpg.convert('L'))
    primary,receipts=extract_akt(image,26,0,0,'difference')
    variants={}
    for width,dx,margin,metric in product((22,26,30),(-3,0,3),(-2,0,2),('difference','density')):
        variants[f'{width}_{dx}_{margin}_{metric}']=extract_akt(image,width,dx,margin,metric)[0]
    native=read_json(RESULTS/'accornero_akt_tight.json.gz')
    predictions={'equal':dict.fromkeys(TIMES,0.)};intervals={}
    for arm,bounds in native['log2_HGF_vs_EGF'].items():
        for site in ('certain_only','include_free_mono'):
            predictions[f'{arm}_{site}']=dict(zip(TIMES,bounds[site][1:]))
        intervals[arm]={site:interval_errors(primary,dict(zip(TIMES,bounds[site][1:])))
                        for site in ('shared_assignment_bounds','separate_assignment_bounds')}
    errors={}
    for arm,forecast in predictions.items():
        uncertainty=[mean(abs(v[t]-forecast[t]) for t in TIMES) for v in variants.values()]
        errors[arm]=dict(mae=mean(abs(primary[t]-forecast[t]) for t in TIMES),
                         extraction_range=[min(uncertainty),max(uncertainty)],
                         sign_matches=sum(primary[t]*forecast[t]>0 for t in TIMES))
    return dict(lock_sha256=lock_sha,measured_log2_HGF_EGF=primary,primary_physical_lanes=receipts,
                extraction_sensitivities=variants,predictions=predictions,errors=errors,interval_errors=intervals)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('freeze','score'));cli.add_argument('image',type=Path)
    cli.add_argument('--freeze-sha');args=cli.parse_args()
    if args.phase=='freeze':
        save(LOCK,freeze(args.image))
    else:
        save(SCORE,measure(args.image,args.freeze_sha))
