"""951. Reselect per draw from all additions and prior exact crossed-draw winners."""
from pathlib import Path
import json
import sys
import numpy as np
from scripts.systems_growth_susceptibility_score import reduce_field, replay_minima
from scripts.systems_growth_transport import unique
from scripts import systems_growth_geometry as src

base = src.base
old = src.prior.old
SCORE = 'a83f8ef9b36dac54a85405b84dab4d5d37b6a7e49e2596db3cac85ee3e95aade'
OUT = src.OUT/'scores'


def mix(labels):
    base_names,index = old.mix(labels[:335]+labels[-1:])
    grid = [labels.index('old231.'+k) for k in src.GRID]
    members = [(i,i) for i in range(335,663)]+[(i,j) for i in range(335) for j in grid]
    members.extend([(grid[0],j) for j in grid[1:]])
    members.append((663,663))
    names = base_names[:-1]+[labels[i] if i==j else labels[i]+'+'+labels[j] for i,j in members]
    assert len(names)==len(set(names))==57952 and len(labels)==664
    return names,np.vstack([index[:-1],members])


def groups(ix,labels):
    def prior(last):
        return np.flatnonzero((ix[:,1]<last)|((ix==last).all(1)))
    def subset(eligible):
        return np.flatnonzero(np.isin(ix,eligible).all(1))
    seen = np.flatnonzero((ix[:,0]==ix[:,1])&(ix[:,1]<663))
    grid = [labels.index('old231.'+k) for k in src.GRID]
    legacy = np.r_[np.arange(169),np.arange(335,663)]
    only = [j for j in range(335,663)
            if set(labels[j][7:].split(':')[-1].split('+')).issubset(src.GRID)]
    assert len(only)==13
    return dict(all=np.arange(len(ix)-1),previous=prior(326),all327=np.flatnonzero(ix[:,1]<327),
                singles=seen[np.isin(ix[seen,0],list(range(335))+grid)],controls=subset(range(327,335)),
                pre_shift=prior(317),before_grid=np.flatnonzero(ix[:,1]<335),
                old231=seen[np.isin(ix[seen,0],legacy)],grid231=subset(only),
                matched=subset([327,330,331,332,333]))


def decide(panels):
    def passes(k):
        return all(min(g['ci']['0.975'][0],g['worst_deletion'])>0
                   for g in (panels[s+'_date']['groups'][k] for s in base.SIZES))
    checks = ('anchor','center951','summary951','uncoupled951','reversed951','matched')
    return {k:passes(k) for k in ('all',*checks)}|{'attribution':all(map(passes,checks))}


def load(pin):
    folder = src.OUT/'issued'
    assert __debug__ and base.digest(folder/'issued.json')==pin
    receipt = json.loads((folder/'issued.json').read_text())
    assert receipt['plan']==src.PLAN==base.digest(Path('docs/systems_growth_geometry_plan.md'))
    assert receipt['study']==951 and receipt['code']==base.digest(Path(src.__file__))
    assert receipt['parent']==src.PARENT and receipt['history']==src.HISTORY
    for name,digest in receipt['files'].items():
        assert base.digest(folder/name)==digest
    banks = {}
    for site,(r,labels,p) in src.prior.load(src.PARENT).items():
        with np.load(folder/(site+'.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            assert z['names'].tolist()==src.NAMES
            more,rest = src.legacy(site,r.center,labels,p)
            extra = z['values']
            preds = np.column_stack([p,extra[:,:-1],rest,extra[:,-1]])
        assert preds.shape==(len(r),664) and np.isfinite(preds).all()
        unique(preds)
        banks[site] = r,labels+src.NAMES[:-1]+more+src.NAMES[-1:],preds
    return banks


def assess(key,r,p,y,labels,previous):
    names,ix = mix(labels)
    roster = groups(ix,labels)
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
    pos = {k:i for i,k in enumerate(names)}
    prior = src.prior.OUT/(key+'.npz')
    assert base.digest(prior)==previous['files'][prior.name]
    with np.load(prior) as z:
        ids = np.asarray([pos[k] for k in z['names']])
        assert len(ids)==53302 and set(ids)==set(roster['previous'])
        assert tags==z['omissions'].tolist() and len(w)==len(z['winners'])
        assert z['groups'].tolist()[:2]==['all','previous']
        selected = reduce_field(ix,ids[z['winners'][:,:2]],326)
        points,best,winners = replay_minima(p,y,w,ix,roster,selected,ids,z['mae'])
    fixed = dict(previous_winner=int(winners[0,1]),expanded_winner=int(winners[0,0]),
                 anchor=pos['no_noise897+raw906'])
    fixed.update({k:pos[k] for k in ['nci','recovery','susceptibility897','raw906','heterogeneity906','factors921','contextual933',*labels[309:335],*['old231.'+k for k in src.GRID]]})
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
    print(key,out['mae'],out['rank'],out['groups']['all'],out['groups']['anchor']['gain'],flush=True)
    return out


def main(pin):
    banks = load(pin)
    OUT.mkdir()
    prior = src.prior.OUT/'summary.json'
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
    summary = dict(study=951,issued=pin,previous=SCORE,plan=src.PLAN,code=base.digest(Path(__file__)),
                   outcomes=old.SCORED,files=files,panels=panels,passed=decide(panels))
    dest = OUT/'summary.json'
    dest.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(base.digest(dest))


if __name__=='__main__':
    main(sys.argv[1])
