"""Partial identification of pinball-loss differences when enrolled p21 observations are missing."""
import inspect
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json
from repeat_p21_probability109_issue import checked,stream_packet
from repeat_p21_probability_review import remote

LEVELS=np.arange(1,10)/10


def contrast_bounds(nominee,rival,levels=LEVELS):
    """Sharp per-cell range of rival loss minus nominee loss over one shared unknown label."""
    levels = np.asarray(levels, dtype=float)
    if levels.ndim != 1 or not levels.size or not np.isfinite(levels).all() or np.any((levels < 0) | (levels > 1)):
        raise ValueError('Provide finite quantile probabilities between zero and one')
    if nominee.shape!=rival.shape or nominee.ndim!=2 or nominee.shape[1]!=len(levels):
        raise ValueError('Different cell or quantile layout')
    # Both losses have the same slope outside their outermost knots. All finite
    # extrema of their continuous difference are reached on an issued quantile.
    knots=np.concatenate([nominee,rival],axis=1)
    def loss(q):
        e=knots[:,:,None]-q[:,None,:]
        return np.maximum(e*levels,e*(levels-1)).mean(2)
    contrast=loss(rival)-loss(nominee)
    return contrast.min(1),contrast.max(1)


def report_bounds(cube,y,names):
    j=names.index('mixture');known=np.isfinite(y);missing=~known;n=len(y)
    if cube.shape!=(n,len(names),9) or n==0 or not np.isfinite(cube).all():raise ValueError('Invalid issued field')
    observed=y[known,None,None]-cube[known]
    scores=np.maximum(observed*LEVELS,observed*(LEVELS-1)).mean(2).sum(0)
    pairs={}
    for k,name in enumerate(names):
        if k==j:continue
        interval=contrast_bounds(cube[missing,j],cube[missing,k])
        pairs[name]=dict(lower=(scores[k]-scores[j]+interval[0].sum())/n,
                         upper=(scores[k]-scores[j]+interval[1].sum())/n)
    out={}
    for field in ('registered','expanded'):
        eligible=[k for k in pairs if k!='whole_kinetic_feature_removal' or field=='expanded']
        lower=min(eligible,key=lambda v:pairs[v]['lower']);upper=min(eligible,key=lambda v:pairs[v]['upper'])
        out[field]=dict(sharp_lower=float(pairs[lower]['lower']),limiting_lower_rival=lower,
                        conservative_upper=float(pairs[upper]['upper']),limiting_upper_rival=upper)
    return dict(**out,pairs=pairs,issued=n,observed=int(known.sum()),missing=int(missing.sum()))


def run(studies,repo):
    root=studies/'2026-12-07-repeat-erk-akt-feasibility/p53/p21_probability109'
    while not (root/'results.json').is_file():time.sleep(20)
    scored=json.loads((root/'results.json').read_text());adapter=studies/'2026-12-07-repeat-tabdpt-gpu/post_reboot/transport/remote_capacity.py'
    worker="import numpy as np,io,sys,json\nLEVELS=np.arange(1,10)/10\n"
    worker+=inspect.getsource(contrast_bounds)+'\n'+inspect.getsource(report_bounds)
    worker+="""
with np.load(io.BytesIO(sys.stdin.buffer.read())) as b:answer=report_bounds(b['q'],b['y'],b['names'].tolist())
print(json.dumps(answer,allow_nan=False))
"""
    evidence={}
    for g,cohorts in scored['groups'].items():
        evidence[g]={}
        for c,receipt in cohorts.items():
            dest=checked(root/'issued'/(g+'_'+c+'.npz'),receipt['forecast'])
            control=checked(root/'no_kinetic_features'/(g+'_'+c+'.npz'),receipt['control'])
            with np.load(dest) as p,np.load(control) as a,np.load(checked(root/'outcomes'/(g+'.npz'),receipt['outcome'])) as t:
                np.testing.assert_equal(a['ids'],p['ids']);target=dict(zip(t['ids'],t['target']))
                normalized=(np.array([target[i] for i in p['ids']])-p['last'])/p['scale']
                raw=stream_packet(q=np.concatenate([p['normalized'],a['normalized'][:,None,:]],axis=1),y=normalized,
                    names=np.append(p['names'],'whole_kinetic_feature_removal'))
            result=json.loads(remote(adapter,worker,'bounds',raw))
            if result['observed']!=receipt['observed'] or result['issued']!=receipt['issued']:raise ValueError('Changed target availability')
            evidence[g][c]=result
    full=dict(groups=evidence,issue=scored['issue'],scored=digest(root/'results.json'),source=digest(Path(__file__)),
        interpretation='If each enrolled nucleus had a defined hour-22 measurement on the same scale, the limits cover all possible values for missing outcomes. Division or death may make that hypothetical signal undefined.',
        uncertainty='Partial-identification bounds conditional on the enrolled acquisition. Sampling uncertainty is reported separately.')
    save_json(root/'missingness_bounds.json',full)
    save_json(repo/'results/repeat_p21_probability109_missingness.json',full)


if __name__=='__main__':run(*(Path(p).resolve() for p in sys.argv[1:3]))
