"""1033. Extend study 1026 while preserving every prior comparison."""
from pathlib import Path
import json
import sys
import numpy as np
from scripts.systems_growth_susceptibility_score import replay_minima
from scripts import systems_growth_conditional as src

base = src.base
old = src.prior.old
OUT = src.OUT/'scores'


def field(labels):
    base_names,ix,previous = src.prior.field(labels[:799])
    singles = ix[previous['singles'],0]
    extra = [(i,i) for i in range(799,808)]
    for j in range(798,808):
        extra.extend((i,j) for i in singles)
        extra.extend((i,j) for i in range(798,j))
    extra.append((808,808))
    names = base_names+[labels[i] if i==j else labels[i]+'+'+labels[j] for i,j in extra]
    assert len(names)==len(set(names))==117692 and len(labels)==809
    entries = np.vstack([ix,extra])
    def subset(eligible):
        return np.flatnonzero(np.isin(entries,eligible).all(1))
    recent = list(range(799,808))
    matched = [*np.unique(ix[previous['matched']]),798,*recent]
    groups = dict(all=np.arange(len(names)-1),previous=np.arange(len(ix)))
    groups.update({'1026_'+k:v for k,v in previous.items()})
    groups.update(singles=np.r_[previous['singles'],len(ix)-1,np.arange(len(ix),len(ix)+9)],
                  controls=subset(range(799,808)),matched=subset(matched),new_matched=subset(recent[-4:]))
    return names,entries,groups


def decide(panels):
    checks = ('matched','new_matched','nopair1033','center1033','displaced1033','isotropic1033','static1033')
    def assess(view):
        def passes(k):
            return all(min(g['ci']['0.975'][0],g['worst_deletion'])>0
                       for g in (panels[s+'_'+view]['groups'][k] for s in base.SIZES))
        return {k:passes(k) for k in ('all',*checks)}|{'attribution':all(map(passes,checks))}
    return {k:assess(k) for k in ('date','single','multiple')}


def load(pin):
    folder = src.OUT/'issued'
    assert __debug__ and base.digest(folder/'issued.json')==pin
    receipt = json.loads((folder/'issued.json').read_text())
    assert receipt['plan']==src.PLAN==base.digest(Path('docs/systems_growth_conditional_plan.md'))
    assert receipt['study']==1033 and receipt['code']==base.digest(Path(src.__file__))
    assert receipt['parent']==src.PARENT and receipt['history']==src.grid.HISTORY
    assert receipt['roster']==base.ROSTER
    for name,digest in receipt['files'].items():
        assert base.digest(folder/name)==digest
    banks = {}
    for site,(r,labels,p) in src.prior.load(src.PARENT).items():
        with np.load(folder/(site+'.npz')) as z:
            np.testing.assert_array_equal(z['ids'],r.center)
            assert z['names'].tolist()==src.NAMES
            extra = z['values']
            preds = np.column_stack([p,extra])
        assert preds.shape==(len(r),809) and np.isfinite(preds).all()
        assert src.identity(preds)==receipt['duplicate'][site]
        banks[site] = r,labels+src.NAMES,preds
    return banks


def prior_winners(row):
    # previous988 denotes an actual 988 forecast. Its name must not collide
    # with the separate 988 point winner being held fixed here.
    winners = dict(previous_winner=int(row[1]),expanded_winner=int(row[0]))
    for j,key in enumerate(('winner1019','winner1012','winner1008','winner1003','winner998','winner992','winner988','previous984','previous979','previous974L',
                            'previous974','previous968','previous956','previous951','previous946')):
        winners[key] = int(row[3+2*j])
    return winners


def assess(key,r,p,y,labels,previous,dense):
    names,ix,roster = field(labels)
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
        assert len(ids)==112897 and set(ids)==set(roster['previous'])
        assert tags==z['omissions'].tolist() and len(w)==len(z['winners'])
        assert z['groups'].tolist()[:2]==['all','previous']
        # Exact legacy minima suffice for inherited groups. Re-evaluate the
        # new pairs and all singles and matched controls for the larger groups.
        selected = np.unique(np.r_[ids[z['winners'].ravel()],roster['singles'],roster['matched'],
                                    np.arange(len(ids),len(ix))])
        points,best,winners = replay_minima(p,y,w,ix,roster,selected,ids,z['mae'])
    fixed = prior_winners(winners[0])
    fixed.update(challenger=pos['direct891+grid974'],endpoint=pos['linear979+uncorrected979'],
                 leaderFF=pos['old231.dose_ordered+geometry951'],leaderFG=pos['pair891+pool933'],
                 anchor=pos['no_noise897+raw906'])
    fixed['coverage'] = fixed['leaderFG' if dense else 'leaderFF']
    fixed.update({k:pos[k] for k in ['nci','recovery','susceptibility897','raw906','heterogeneity906','factors921','contextual933',*labels[309:335],*['old231.'+k for k in src.grid.GRID],*labels[663:808]]})
    assert len(fixed)==205 and set(fixed).isdisjoint(roster)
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


def main(pin,score_pin):
    banks = load(pin)
    OUT.mkdir()
    prior = src.prior.OUT/'summary.json'
    assert base.digest(prior)==score_pin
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
        with np.load(src.OUT/'issued'/(site+'.npz')) as packet:
            dense = np.median(packet['donors'])>=30
        single = r.groupby('pair').line.transform('nunique').to_numpy()==1
        complete = np.ones(len(y),bool)
        for view,mask in zip(('date','experiment','single','multiple'),(complete,complete,single,~single),strict=True):
            key = site+'_'+view
            panels[key] = assess(key,r[mask],p[mask],y[mask],labels,earlier,dense)
    files = {k+'.npz':base.digest(OUT/(k+'.npz')) for k in panels}
    summary = dict(study=1033,issued=pin,previous=score_pin,plan=src.PLAN,code=base.digest(Path(__file__)),
                   outcomes=old.SCORED,files=files,panels=panels,passed=decide(panels))
    dest = OUT/'summary.json'
    dest.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(base.digest(dest))


if __name__=='__main__':
    main(*sys.argv[1:])
