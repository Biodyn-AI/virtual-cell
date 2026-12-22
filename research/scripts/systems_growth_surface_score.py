"""891. Pair-balanced growth errors with full-field reselection on every crossed draw."""
from pathlib import Path
import json
import sys
import numpy as np
from scripts import systems_growth_surface as src

base = src.base
old = src.context.old
SCORE = 'ac4427122551d211083f62fec91cd9a4612d3380f694c14e2445b933a0a8da04'
OUT = src.OUT/'scores'


def groups(ix):
    # A previous nominee was a single only, then admitted to the next mixture field.
    def prior(last):
        return np.flatnonzero((ix[:,1]<last)|((ix==last).all(1)))
    return dict(all=np.arange(len(ix)-1),previous=prior(263),all264=np.flatnonzero(ix[:,1]<264),
                singles=np.arange(272),controls=np.flatnonzero((ix[:,0]>=264)&(ix[:,1]<272)),
                pre_controls=prior(254))


def decide(panels):
    def passes(k):
        return all(min(g['ci']['0.975'][0],g['worst_deletion'])>0
                   for g in (panels[s+'_date']['groups'][k] for s in base.SIZES))
    checks = ('empty891','pair891','permuted891')
    return {k:passes(k) for k in ('all',*checks)}|{'attribution':all(map(passes,checks))}


def load(pin):
    folder = src.OUT/'issued'
    assert __debug__ and base.digest(folder/'issued.json')==pin
    receipt = json.loads((folder/'issued.json').read_text())
    assert receipt['plan']==src.PLAN==base.digest(Path('docs/repeat_systems_growth_surface_plan.md'))
    assert receipt['study']==891 and receipt['code']==base.digest(Path(src.__file__))
    assert receipt['parent']==src.PARENT
    for name,digest in receipt['files'].items():
        assert base.digest(folder/name)==digest
    banks = {}
    for site,(r,labels,p) in src.context.load(src.PARENT).items():
        with np.load(folder/(site+'.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            assert z['names'].tolist()==src.NAMES
            preds = np.column_stack([p,z['values']])
        assert preds.shape==(len(r),273) and np.isfinite(preds).all()
        src.context.src.prior.unique(preds)
        banks[site] = r,labels+src.NAMES,preds
    return banks


def assess(key,r,p,y,labels,previous):
    names,ix = old.mix(labels)
    roster = groups(ix)
    third = 'experiment' if key.endswith('experiment') else 'date'
    tags,deleted = old.omissions(r,third)
    nd = len(tags)
    w = np.empty((nd+2048,len(y)))
    w[:nd] = deleted
    del deleted
    used = nd
    for chunk in old.draws(r,third,2048):
        w[used:used+len(chunk)] = chunk
        used += len(chunk)
    w = w[:used]
    points,best,winners = old.evaluate(p,y,w,ix,roster)
    pos = {k:i for i,k in enumerate(names)}
    prior = src.context.OUT/(key+'.npz')
    assert base.digest(prior)==previous['files'][prior.name]
    with np.load(prior) as z:
        ids = np.asarray([pos[k] for k in z['names']])
        assert len(ids)==34717 and set(ids)==set(roster['previous'])
        np.testing.assert_allclose(points[ids],z['mae'],rtol=0.,atol=2.e-10)
    fixed = dict(previous_winner=int(winners[0,1]),expanded_winner=int(winners[0,0]),
                 paired885=pos['on885+off885'])
    fixed.update({k:pos[k] for k in ['nci','recovery',*src.NAMES[:-1]]})
    a,b = ix[list(fixed.values())].T
    contrast = abs(.5*(p[:,a]+p[:,b])-y[:,None])-abs(p[:,[-1]]-y[:,None])
    gains = np.column_stack([best-w@abs(p[:,[-1]]-y[:,None]),w@contrast])
    del w
    long = np.vstack([block@contrast for block in old.draws(r,third,32768)])
    keys = [*roster,*fixed]
    out = dict(wells=len(r),pairs=r.pair.nunique(),mae=points[-1],
               rank=int(1+(points[:-1]<points[-1]).sum()),draws=used-nd,fixed_draws=len(long),groups={})
    for j,(k,i) in enumerate(zip(keys,[*winners[0],*fixed.values()],strict=True)):
        g = gains[:,j]
        info = dict(winner=names[i],mae=points[i],gain=g[0],pct=100*g[0]/points[i],
                    ci=old.stats(g[nd:]),worst_deletion=g[1:nd].min(),negative=int((g[1:nd]<=0).sum()))
        if k in fixed:
            info['fixed_ci'] = old.stats(long[:,j-len(roster)])
        out['groups'][k] = info
    np.savez_compressed(OUT/(key+'.npz'),names=names,mae=points,groups=keys,omissions=tags,
                        gains=gains,winners=winners,fixed_draws=long)
    print(key,out['mae'],out['rank'],out['groups']['all'],out['groups']['pair891']['gain'],flush=True)
    return out


def main(pin):
    banks = load(pin)
    OUT.mkdir()
    prior = src.context.OUT/'summary.json'
    assert base.digest(prior)==SCORE
    earlier = json.loads(prior.read_text())
    assert earlier['issued']==src.PARENT and earlier['outcomes']==old.SCORED
    reader = base.release('nci_unmeasured_scored',old.SCORED,manifest='release.sha256')
    panels = {}
    for site in ('FG','FF'):
        r,labels,p = banks[site]
        with np.load(reader('held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            y = z['values']
        assert y.shape==(len(r),) and np.isfinite(y).all()
        single = r.groupby('pair').line.transform('nunique').to_numpy()==1
        complete = np.ones(len(y),bool)
        for view,mask in zip(('date','experiment','single','multiple'),(complete,complete,single,~single),strict=True):
            key = site+'_'+view
            panels[key] = assess(key,r[mask],p[mask],y[mask],labels,earlier)
    files = {k+'.npz':base.digest(OUT/(k+'.npz')) for k in panels}
    summary = dict(study=891,issued=pin,previous=SCORE,plan=src.PLAN,code=base.digest(Path(__file__)),
                   outcomes=old.SCORED,files=files,panels=panels,passed=decide(panels))
    dest = OUT/'summary.json'
    dest.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(base.digest(dest))


if __name__=='__main__':
    main(sys.argv[1])
