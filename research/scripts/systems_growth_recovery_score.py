"""877. Crossed resampling and independent deletion of grouping levels."""
from itertools import combinations
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

from scripts import systems_growth_recovery as net

SCORED = 'ea9230549e0593314333e724f2f20f06fb92e4e61ea37da023a7cc6ed5585745'
DEST = net.OUT/'scores'


def mix(labels):
    base = list(range(len(labels)-1))
    ix = [(i,i) for i in base] + list(combinations(base,2)) + [(len(base),len(base))]
    names = [labels[i] if i==j else labels[i]+'+'+labels[j] for i,j in ix]
    if len(set(names))!=len(names):
        raise ValueError('Ambiguous mixture names')
    return names,np.asarray(ix)


def groups(ix):
    return {'all':np.arange(len(ix)-1),'singles':np.arange(244),
            'historical':np.flatnonzero(ix[:,1]<240),'original466':np.flatnonzero(ix[:,1]<239)}


def omissions(r,third):
    pair = np.unique(r.pair,return_inverse=True)[1]
    def weight(keep):
        count = np.bincount(pair[keep],minlength=pair.max()+1)
        return keep.astype(float)/np.maximum(1,count[pair])/np.count_nonzero(count)
    tags = ['all']
    weights = [weight(np.ones(len(pair),bool))]
    for k in ['pair','line',third]:
        values = r[k].to_numpy()
        for v in np.unique(values):
            tags.append(k+'='+str(v))
            weights.append(weight(values!=v))
    return tags,np.stack(weights)


def draws(r,third,n):
    rng = np.random.default_rng(20261207)
    codes = [np.unique(r[k],return_inverse=True)[1] for k in ['pair','line',third]]
    basic = (1/np.bincount(codes[0])[codes[0]]).astype('float32')
    for start in range(0,n,40):
        weights = np.broadcast_to(basic,(min(40,n-start),len(r))).copy()
        for idx in codes:
            size = int(idx.max())+1
            sampled = rng.multinomial(size,np.full(size,1/size),size=len(weights))
            weights *= sampled[:,idx]
        totals = weights.sum(axis=1)
        keep = totals>0
        if keep.any():
            yield weights[keep].astype(float)/totals[keep,None]


def evaluate(p,y,w,ix,fields,width=384):
    points = np.empty(len(ix))
    best = np.full((len(w),len(fields)),np.inf)
    winners = np.zeros(best.shape,dtype=int)
    for start in range(0,len(ix),width):
        ids = ix[start:start+width]
        a,b = ids.T
        losses = np.abs((p[:,a]+p[:,b])/2-y[:,None])
        scores = w@losses
        stop = start+len(ids)
        points[start:stop] = scores[0]
        for j,index in enumerate(fields.values()):
            part = index[(index>=start)&(index<stop)]
            if not len(part):
                continue
            view = scores[:,part[0]-start:part[-1]-start+1] if part[-1]-part[0]+1==len(part) else scores[:,part-start]
            choose = view.argmin(1)
            lower = view[np.arange(len(w)),choose]
            better = lower<best[:,j]
            winners[better,j] = part[choose[better]]
            best[better,j] = lower[better]
    assert np.isfinite(best).all()
    return points,best,winners


def load(pin):
    folder = net.OUT/'issued'
    assert __debug__ and net.digest(folder/'issued.json')==pin
    receipt = json.loads((folder/'issued.json').read_text())
    assert receipt['plan']==net.PLAN and receipt['code']==net.digest(Path(net.__file__))
    assert receipt['bank']==net.BANK and receipt['feature']==net.FEATURE and receipt['roster']==net.ROSTER
    records = {}
    for site in net.SIZES:
        rows = net.roster(site,'held')
        old,p = net.previous(site,rows)
        path = folder/(site+'.npz')
        assert net.digest(path)==receipt['files'][path.name]
        with np.load(path) as z:
            np.testing.assert_array_equal(rows.center,z['ids'])
            assert z['names'].tolist()==net.NAMES
            a = z['values']
        assert np.isfinite(a).all() and a.shape==(len(rows),5)
        np.testing.assert_array_equal(a[:,-1],(a[:,0]+a[:,1])/2)
        np.testing.assert_array_equal(a[:,-2],(a[:,0]+a[:,2])/2)
        if records:
            assert records['FF'][1]==old+net.NAMES
        records[site] = rows,old+net.NAMES,np.column_stack([p,a])
    return records


def stats(gain):
    return {str(level):np.quantile(gain,[(1-level)/2,(1+level)/2]).tolist()
            for level in (.95,.975,.99375)}


def assess(site,view,rows,labels,p,y):
    started = time.monotonic()
    key = site+'_'+view
    third = 'experiment' if view=='experiment' else 'date'
    names,ix = mix(labels)
    fields = groups(ix)
    tags,deleted = omissions(rows,third)
    # Build weights once per view. A block never holds the full draw-by-rival matrix.
    n = len(deleted)
    w = np.empty((n+2048,len(rows)))
    w[:n] = deleted
    del deleted
    count = n
    for b in draws(rows,third,2048):
        w[count:count+len(b)] = b
        count += len(b)
    w = w[:count]
    points,best,winners = evaluate(p,y,w,ix,fields)
    old = net.release('nci_vote_historical',net.BANK,'2026-12-17-nci-466/')
    prior = pd.read_csv(old(key+'_points.csv')).set_index('name').mae
    assert len(prior)==28681
    np.testing.assert_allclose(pd.Series(points,index=names).loc[prior.index],prior,rtol=0.,atol=2.e-10)
    fixed = {'466_winner':int(winners[0,3]),'single_winner':int(winners[0,1]),'nci':names.index('nci')}
    fixed.update({k:names.index(k) for k in net.NAMES[:-1]})
    ids = list(fixed.values())+[len(ix)-1]
    a,b = ix[ids].T
    losses = np.abs((p[:,a]+p[:,b])/2-y[:,None])
    controls = w@losses
    del w
    gains = np.column_stack([best,controls[:,:-1]])-controls[:,[-1]]
    keys = list(fields)+list(fixed)
    long = np.vstack([block@losses for block in draws(rows,third,32768)])
    contrast = long[:,:-1]-long[:,[-1]]
    out = dict(wells=len(rows),pairs=rows.pair.nunique(),mae=points[-1],
               rank=int(1+(points[:-1]<points[-1]).sum()),draws=count-n,fixed_draws=len(long),groups={})
    for j,(group,rival) in enumerate(zip(keys,[*winners[0],*fixed.values()],strict=True)):
        gain = gains[:,j]
        info = dict(winner=names[rival],mae=points[rival],gain=gain[0],pct=100*gain[0]/points[rival],
                    ci=stats(gain[n:]),worst_deletion=gain[1:n].min(),negative=int((gain[1:n]<=0).sum()))
        if group in fixed:
            info['fixed_ci'] = stats(contrast[:,j-len(fields)])
        out['groups'][group] = info
    np.savez_compressed(DEST/(key+'.npz'),names=names,mae=points,groups=keys,omissions=tags,
                        gains=gains,winners=winners,fixed_draws=contrast)
    print(key,out['mae'],out['rank'],out['groups']['all'],round(time.monotonic()-started,1),flush=True)
    return out


def main(pin):
    banks = load(pin)
    DEST.mkdir()
    reader = net.release('nci_unmeasured_scored',SCORED,manifest='release.sha256')
    summaries = {}
    for site in ('FG','FF'):
        rows,labels,p = banks[site]
        with np.load(reader('held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(rows.center,z['ids'])
            y = z['values']
        assert y.shape==(len(rows),) and np.isfinite(y).all()
        single = rows.groupby('pair').line.transform('nunique').to_numpy()==1
        for view in ('date','experiment','single','multiple'):
            keep = single if view=='single' else ~single if view=='multiple' else np.ones(len(rows),bool)
            summaries[site+'_'+view] = assess(site,view,rows[keep],labels,p[keep],y[keep])
    passed = {k:all(summaries[s+'_date']['groups'][k]['ci']['0.975'][0]>0 and
                    summaries[s+'_date']['groups'][k]['negative']==0 for s in net.SIZES)
              for k in ('all','disconnected_blend')}
    files = {k+'.npz':net.digest(DEST/(k+'.npz')) for k in summaries}
    summary = dict(study=877,issued=pin,code=net.digest(Path(__file__)),outcomes=SCORED,
                   files=files,passed=passed,panels=summaries)
    out = DEST/'summary.json'
    out.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(net.digest(out))


if __name__=='__main__':
    main(sys.argv[1])
