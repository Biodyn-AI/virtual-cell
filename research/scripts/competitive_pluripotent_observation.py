"""Transfer a pseudobulk RNA change to an approximate single-cell log or NTC-standardized observation."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from competitive_crispri import dump,load
from competitive_pluripotent import assess,outcome_digest,read_npz


def observation(effect,control,prevalence,relative_depth):
    p=np.clip(np.nan_to_num(prevalence),0.,1.)
    safe=np.where(p>0,p,1.)
    m0=np.maximum(np.expm1(control),0.)*relative_depth
    m1=np.maximum(np.expm1(effect+control),0.)*relative_depth
    pos_log=np.log1p(m0/safe)
    delta=p*(np.log1p(m1/safe)-pos_log)
    sd=np.maximum(np.sqrt(p*(1.-p))*pos_log,.25)
    return dict(population_log=np.nan_to_num(delta).astype(np.float32),ntc_z=np.nan_to_num(delta/sd).astype(np.float32))


def make(bank,control_path,split):
    with gzip.open(control_path,'rt') as stream:rows=list(csv.DictReader(stream))
    counts=Counter(r['symbol'] for r in rows)
    f={r['symbol']:float(r['ctrl_frac_expr']) for r in rows if counts[r['symbol']]==1}
    p=np.array([f.get(g,0.) for g in bank['genes']])
    fit=np.isin(bank['targets'],split['splits']['development'])&bank['eligible']
    cols=(bank['h1_cpm']>=1)&~np.isin(bank['genes'],bank['targets'])
    source=bank['H1']; amplitude=np.median(np.abs(source[np.ix_(fit,cols)]))
    all_predictions={};scales={}
    for site,depth,rule in [('nour',1.,'ntc_z'),('feng',2.,'population_log')]:
        candidate=observation(source,bank['h1_control'],p,depth)[rule]
        scale=float(amplitude/np.median(np.abs(candidate[np.ix_(fit,cols)])))
        all_predictions[site+'_observation']=candidate
        all_predictions[site+'_blend']=.5*(source+scale*candidate)
        scales[site]=scale
    return all_predictions,scales


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='command',required=True)
    fit=sub.add_parser('freeze')
    for k in ('bank','control','split','outputs','receipt'):fit.add_argument(k,type=Path)
    check=sub.add_parser('score')
    for k in ('bank','original_receipt','forecasts','receipt','held','output'):check.add_argument(k,type=Path)
    check.add_argument('site',choices=['nour','feng'])
    a=cli.parse_args(); bank=read_npz(a.bank)
    if a.command=='freeze':
        arrays,scales=make(bank,a.control,json.loads(a.split.read_bytes()))
        np.savez_compressed(a.outputs,**arrays)
        receipt=dict(controls_sha256=sha256(a.control.read_bytes()).hexdigest(),split_sha256=sha256(a.split.read_bytes()).hexdigest(),
                     scales=scales,forecasts={k:sha256(v.tobytes()).hexdigest() for k,v in arrays.items()},
                     fixed_method={s:s+'_blend' for s in ('nour','feng')})
        dump(a.receipt,receipt)
    else:
        frozen=load(a.receipt); arrays=read_npz(a.forecasts)
        for k,v in arrays.items():
            if sha256(v.tobytes()).hexdigest()!=frozen['forecasts'][k]:raise ValueError('Changed observer forecasts')
        custom={k:v for k,v in arrays.items() if k.startswith(a.site+'_')}
        held=read_npz(a.held); metrics=assess(held,bank,a.original_receipt,custom)
        metrics.update(split=held['split'].item(),fixed_method=frozen['fixed_method'][a.site],
                       forecast_sha256=sha256(a.receipt.read_bytes()).hexdigest(),held_content_sha256=outcome_digest(held))
        dump(a.output,metrics)
