"""992. In-sample bound for all nondecreasing maps of a scalar forecast preference."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scripts.systems_growth_calibration_verify import OUT,v,parent

ENDPOINTS = '2e04dac8a1be559a7500abb1e0a5262646fed9fe90811fb7484a8964e99da471'


def limits(a,b,y,rank,mass,q):
    # For any level t, the affected records have to form a suffix. Integrate
    # the least costly admissible derivative and attain it by a primal check.
    d = b-a
    cross = np.divide(y-a,d,out=np.zeros_like(d),where=d!=0.)
    cuts = np.unique(np.r_[0.,cross[(cross>0.)&(cross<1.)],1.])
    order = np.argsort(rank,kind='stable')
    starts = np.r_[0,np.flatnonzero(np.diff(rank[order]))+1,len(rank)]
    mixture = np.column_stack([q,1.-np.asarray(q)])
    bound = mixture@(mass@abs(a-y))
    jumps = np.zeros((len(q),len(starts)))
    weight = mass[:,order]*abs(d[order])
    crossing = cross[order]
    for left,right in zip(cuts[:-1],cuts[1:],strict=True):
        # Use the derivative immediately to the right of the lower limit.
        step = weight*np.where(crossing<=left,1.,-1.)
        suffix = np.zeros((2,len(starts)))
        suffix[:,:-1] = np.cumsum(step[:,::-1],axis=1)[:,::-1][:,starts[:-1]]
        derivatives = mixture@suffix
        take = np.argmin(derivatives,axis=1)
        bound += (right-left)*derivatives[np.arange(len(q)),take]
        jumps[np.arange(len(q)),take] += right-left
    h = np.cumsum(jumps,axis=1)
    assert h.min()>=0 and h.max()<=1.+1.e-11
    h = np.repeat(h[:,:-1],np.diff(starts),axis=1)
    residual = a[order]+h*d[order]-y[order]
    direct = np.sum(abs(residual)*(mixture@mass[:,order]),axis=1)
    return bound,v.near(bound,direct)


def inputs(site,issued,older):
    name = site+'.npz'
    rows = pd.read_csv(v.original('nci_unmeasured_issued','held/'+site+'_roster.csv.gz'))
    with np.load(v.checked(parent.OUT/'issued'/name,older['files'][name])) as starts:
        np.testing.assert_array_equal(rows.center,starts['ids'])
        labels = starts['names'].tolist()
        a = starts['values'][:,labels.index('low979')]
        b = starts['values'][:,[labels.index('linear979'),labels.index('uncorrected979')]].mean(1)
    with np.load(v.checked(OUT/'issued'/name,issued['files'][name])) as packet:
        np.testing.assert_array_equal(rows.center,packet['ids'])
        median = packet['values'][:,0]
        v.near(packet['values'][:,-1],np.median([a,b,median],axis=0))
    with np.load(v.original('nci_unmeasured_scored','held/'+site+'_outcomes.npz')) as obs:
        np.testing.assert_array_equal(rows.center,obs['ids'])
        rows['y'] = obs['values']
    return rows.assign(site=site,a=a,b=b,m=median)


def main(issue_pin,score_pin):
    issued = json.loads(v.checked(OUT/'issued/issued.json',issue_pin).read_text())
    scores = json.loads(v.checked(OUT/'scores/summary.json',score_pin).read_text())
    assert issued['study']==992 and scores['issued']==issue_pin
    older = json.loads(v.checked(parent.OUT/'issued/issued.json',ENDPOINTS).read_text())
    rows = pd.concat([inputs(s,issued,older) for s in ('FF','FG')],ignore_index=True)
    single = rows.groupby(['site','pair']).line.transform('nunique')==1
    q = np.arange(11)/10.
    record = dict(study=992,issue=issue_pin,scores=score_pin,endpoints=ENDPOINTS,
                  code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  diagnostic=True,sri_weight=q.tolist(),panels={})
    for key,table in [('date',rows),('single',rows[single]),('multiple',rows[~single])]:
        a,b,y,m = table[['a','b','y','m']].to_numpy().T
        w = 1./table.groupby(['site','pair']).pair.transform(len).to_numpy()
        mass = np.vstack([np.where(table.site==s,w,0.) for s in ('FF','FG')])
        mass /= mass.sum(axis=1,keepdims=True)
        reference = []
        ratio = np.divide(m-a,b-a,out=np.full_like(a,.5),where=b!=a)
        for i,s in enumerate(('FF','FG')):
            panel = scores['panels'][s+'_'+key]
            v.near(mass[i]@abs(a-y),panel['groups']['low979']['mae'])
            v.near(mass[i]@abs(b-y),panel['groups']['endpoint']['mae'])
            v.near(mass[i]@abs(a+(b-a)*ratio.clip(0,1)-y),panel['mae'])
            reference.append(panel['groups']['previous']['mae'])
        report = dict(earlier=reference)
        for name,signal in [('raw',ratio),('clipped',ratio.clip(0,1))]:
            loss,gap = limits(a,b,y,signal,mass,q)
            excess = loss-(q*reference[0]+(1.-q)*reference[1])
            report[name] = dict(minimum=loss.tolist(),excess=excess.tolist(),
                                bound=float(excess.max()),check=gap)
            print(key,name,'bound',excess.max(),'point check',gap,flush=True)
        record['panels'][key] = report
    path = OUT/'ordering.json'
    with path.open('x') as out:
        json.dump(record,out,indent=2,allow_nan=False)
        out.write('\n')
    print(hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    main(*sys.argv[1:])
