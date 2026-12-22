"""978. Issue memory corrections using only forward predictions and the closed pilot."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.special import expit
from scripts import systems_division_cardinality as parent
from scripts import systems_division_memory as network
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as old
from scripts.repeat_live_observation import images
from scripts.systems_division_history import save
from scripts.systems_division_recalibration import assign
from scripts.systems_division_transitions import corrections,observed,odds


HOME = b.BASE/'2026-12-19-systems-division-memory-score'
PRIOR = 'b5c7dd2d54f730d75727648d02d1071f0d2d42e2e32bc20295959597035d647f'
ISSUE = '851597f1a2353f75384d40b16014fd2979645899efc7c73f5e16fba2cb4b2301'
MODES = ('recent','pooled','binary','first','second','shift','direct','raw','raw_recent','raw_pooled',
         'order','levels','joint')
NAMES = tuple('memory_'+k for k in MODES)


def previous(rel):
    return b.checked(parent.HOME/rel,b.manifest(parent.HOME/'SHA256SUMS',PRIOR)[rel])


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    parent.freeze(b.digest(previous('frozen.sha256')))
    receipt = json.loads(b.checked(network.HOME/'issued.json',ISSUE).read_bytes())
    network.freeze(receipt['lock'])
    b.require(receipt['assessment']==network.EVALUATION and receipt['modes']==list(network.MODES)
              and receipt['seeds']==list(network.SEEDS) and receipt['sites']==list(b.SITES),'Network receipt')
    return receipt


def features(prob):
    split = prob[:,2:].sum(1)
    return np.column_stack((odds(prob[:,1]),odds(split/(split+prob[:,0])),
                            prob[:,2]/split,(prob[:,2]+prob[:,3])/split))


def forecast(prob,raw,lag,f,h,base):
    n = len(lag)
    b.require(h[:n].max()==46 and h[n:].min()==48 and prob.shape==(3,2,len(f),6),'Axes')
    averages = prob.mean(1,dtype=float)
    full,recent,pooled = map(features,averages)
    shifted = full.copy()
    groups = images(f[n:],h[n:])
    for ix in groups:
        shifted[n+ix] = full[n+np.roll(ix,1)]
    variants = dict(joint=full,recent=recent,pooled=pooled,binary=full[:,:2],
                    first=features(prob[0,0].astype(float)),second=features(prob[0,1].astype(float)),shift=shifted)
    zero,info = corrections(raw,lag,f,None)
    models = dict(base=info)
    scores = {}
    for key,extra in variants.items():
        updated,models[key] = corrections(raw,lag,f,extra)
        scores[key] = expit(odds(base)+odds(observed(updated))-odds(observed(zero)))
        if key=='joint':
            scores['direct'] = observed(updated)
    b.require(models['joint']==models['shift'],'Shift changed coefficients')
    scores['raw'],scores['raw_recent'],scores['raw_pooled'] = averages[:,n:,2:].sum(-1)
    scores['levels'],scores['order'] = np.empty_like(base),np.empty_like(base)
    for ix in groups:
        pred = scores['joint'][ix]
        scores['order'][ix] = assign(pred,np.sort(base[ix])[::-1])
        scores['levels'][ix] = assign(base[ix],np.sort(pred)[::-1])
    matrix = np.column_stack([scores[key] for key in MODES])
    b.require(np.isfinite(matrix).all() and matrix.min()>=0 and matrix.max()<=1,'Invalid probabilities')
    return matrix,models


def raw_score(f,y,raw):
    fields = np.unique(f)
    errors = (raw-y[:,None])**2
    means = np.stack([errors[f==value].mean(0) for value in fields])
    draws,mass = old.draws(len(fields))
    summary = {}
    for i,k in enumerate(['recent','pooled'],1):
        gap = means[:,i]-means[:,0]
        summary[k] = dict(gain=gap.mean(),full=means[:,0].mean(),rival=means[:,i].mean(),
                          omissions=((gap.sum()-gap)/(len(fields)-1)).tolist(),
                          intervals=old.limits(draws@gap,mass))
    return summary


def issue(pin):
    receipt = freeze(pin)
    files = {}
    for site in b.SITES:
        name = site+'.npz'
        packet = b.load(b.checked(network.HOME/name,receipt['files'][name]))
        _,raw,f,h,y,anchor = parent.inputs(site)
        x,fields,lag,_,key = b.inputs(site)
        lag = lag[x[:len(lag),0]>=24]
        np.testing.assert_equal(lag>0,y)
        np.testing.assert_equal(fields[x[:,0]>=24],f)
        np.testing.assert_equal(packet['field'],f)
        np.testing.assert_equal(packet['hour'],h)
        np.testing.assert_equal(packet['key'][len(y):],key)
        np.testing.assert_equal(packet['average'],packet['prob'].mean(1,dtype=float))
        values,models = forecast(packet['prob'],raw,lag,f,h,anchor['pred'][:,-1])
        path = HOME/name
        with path.open('xb') as stream:
            np.savez(stream,pred=values,base=anchor['pred'][:,-1],names=NAMES,
                     **{k:anchor[k] for k in ('key','hour','field','birth')})
        files[site] = dict(file=b.digest(path),models=models,pilot=len(y),events=int(y.sum()),queries=len(values))
        print(site,len(y),len(values),flush=True)
    freeze(pin)
    for site,entry in files.items():
        b.checked(HOME/f'{site}.npz',entry['file'])
        b.require(entry['queries']==b.SITES[site][0],'Missing forecast')
    release = dict(study=978,sites=files,names=NAMES,prior=PRIOR,network=ISSUE,lock=pin)
    print('Issued',save(HOME/'issued.json',release),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
