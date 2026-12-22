"""Freeze a dose-transfer comparison given an earlier external assay of the identical drug."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

from human_coupling_v3 import digest
from human_coupling_v3_score import features


def interpolate(concentrations,y,query):
    c,v,q=map(lambda x:np.asarray(x,float),(concentrations,y,query))
    if np.any(np.diff(c)<=0) or c[0]<=0 or np.any(q<0) or len(c)!=len(v):raise ValueError('Invalid concentration series')
    value=np.interp(np.log(np.maximum(q,c[0])),np.log(c),v)
    return np.where(q<c[0],q*v[0]/c[0],value)


def freeze(a,out):
    if out.exists():raise ValueError('Already frozen')
    hist=json.loads((a/'native.json').read_text());h,base=features(hist)
    old=pd.DataFrame(json.loads((a/'held_scores.json').read_text())['primary']['observed']).set_index(['drug','dose']);
    old['c']=pd.Series({(i['drug'],i['dose']):i['micromolar'] for i in hist['rows'] if i['mode']=='full'})
    old['value']*=100/base;old['model']=h.native_full*100/base
    pan=json.loads((a/'pan_frozen.json').read_text());query=pd.DataFrame(pan['forecasts_pct']);rows=[]
    for drug,sub in old.groupby(level='drug'):
        if drug=='clarithromycin':continue
        sub=sub.sort_values('c');q=query[query.drug==drug].sort_values('dose');c=sub.c.to_numpy();target=q.micromolar.to_numpy();values=sub.value.to_numpy()
        carried=interpolate(c,values,target);correction=q.native_full.to_numpy()-interpolate(c,sub.model,target)
        near=np.abs(np.log(target[:,None]/c[None,:])).argmin(1)
        estimates=pd.DataFrame({'drug':drug,'dose':q.dose,'micromolar':target,'prior_nearest':values[near],
                                'prior_interpolated':carried,'prior_drug_extreme':values[np.abs(values).argmax()],
                                'prior_plus_native':carried+correction,'prior_plus_half_native':carried+.5*correction})
        rows.extend(estimates.to_dict('records'))
    out.write_text(json.dumps(dict(frozen_utc=datetime.now(timezone.utc).isoformat(),prior_sha256=digest(a/'held_scores.json'),
                                    pan_forecast_sha256=digest(a/'pan_frozen.json'),forecasts_pct=rows),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('analysis',type=Path);p.add_argument('out',type=Path);a=p.parse_args();freeze(a.analysis,a.out)
