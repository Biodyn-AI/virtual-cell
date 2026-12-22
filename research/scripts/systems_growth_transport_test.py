"""881. Reuse the registered 877 estimand, draws and deletion rules on the expanded field."""
from pathlib import Path
import json
import sys
import numpy as np

from scripts import systems_growth_recovery_score as old

net = old.net
OUT = net.ROOT/'analyses/2026-12-19-systems-growth-transport-test'
PLAN = '523db8106558cffad5dd2695fb4ebe53c87b1c7aeccb52d8888d727ffc2e6332'
PARENT = '713ee9c94d4d9c81227e7533e8138cad3523d0b86ed1fd96ce9d1a21cac81eb8'
PREVIOUS = '7b42e9f7c01f0fe6bc961aee2a418726fa48eb5cd6d06a34d12df6063fcf89c9'
METHODS = ['sparse880','dense880','matched880','uniform880','reverse880','median880',
           'uniform_blend880','reverse_blend880','median_blend880','transport']


def fields(ix):
    # 877 admitted recovery as a single only. Combining it with other methods
    # is the sole difference between the two historical 245-method fields.
    return dict(all=np.arange(len(ix)-1),singles=np.arange(254),
                historical=np.where(ix[:,1]<240)[0],
                previous=np.where((ix[:,1]<244)|((ix==244).all(1)))[0],
                all245=np.where(ix[:,1]<245)[0])


def validate(rows,names,p):
    assert len(set(names))==255 and names[240:]==net.NAMES+METHODS
    assert p.shape==(len(rows),255) and np.isfinite(p).all()
    one = rows.groupby('pair').line.transform('nunique')==1
    np.testing.assert_array_equal(p[:,247],np.where(one,p[:,245],p[:,246]))
    np.testing.assert_array_equal(p[:,249],np.where(one,p[:,246],p[:,245]))
    for k,j in zip(range(251,255),(248,249,250,247),strict=True):
        np.testing.assert_allclose(p[:,k],.65*p[:,j]+.2*p[:,242]+.15*p[:,240],atol=1.e-10,rtol=0.)
    # Screen potential duplicates on a small prefix, then require a full match.
    _,ix = old.mix(names)
    a,b = ix[:-1].T
    near = np.all(abs(.5*(p[:16,a]+p[:16,b])-p[:16,[-1]])<=1.e-10,axis=0)
    for i,j in ix[:-1][near]:
        if np.max(abs(.5*(p[:,i]+p[:,j])-p[:,-1]))<=1.e-10:
            raise ValueError('Duplicate of transport')


def load(pin):
    from scripts import systems_growth_transport as src
    assert __debug__ and net.digest(Path('docs/repeat_systems_growth_transport_test_plan.md'))==PLAN
    assert net.digest(Path(old.__file__))=='422c624a5e8a1004e774c183d4c36b6412bd2b73d91dfc80065398fb34169053'
    folder = src.OUT/'issued'
    assert net.digest(folder/'issued.json')==pin
    receipt = json.loads((folder/'issued.json').read_text())
    assert receipt['plan']==src.PLAN=='b85b7c56ea6496953c3c0f38c4bccf982d7c6d1abd56e6895ea8f5d343f3682a'
    assert receipt['plan']==net.digest(Path('docs/repeat_systems_growth_transport_plan.md'))
    assert receipt['study']==880 and receipt['code']==net.digest(Path(src.__file__))
    assert receipt['parent']==src.PARENT==PARENT and src.NAMES==METHODS
    assert net.digest(folder/"training.npz")==receipt["files"]["training.npz"]
    banks = {}
    for site,(rows,labels,p) in old.load(PARENT).items():
        file = folder/(site+'.npz')
        assert net.digest(file)==receipt['files'][file.name]
        with np.load(file) as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            assert z['names'].tolist()==METHODS
            full = np.column_stack([p,z['values']])
        validate(rows,labels+METHODS,full)
        banks[site] = rows,labels+METHODS,full
    return banks


def contributions(rows,previous,transport,y):
    single = rows.groupby('pair').line.transform('nunique')==1
    delta = abs(previous-y)-abs(transport-y)
    avg = rows.assign(gain=delta,single=single).groupby('pair').agg({'gain':'mean','single':'first'})
    return {k:dict(wells=int((single==one).sum()),pairs=len(part),gain=part.gain.mean(),
                   contribution=part.gain.sum()/len(avg))
            for k,one in [('single',True),('multiple',False)] if len(part:=avg[avg.single==one])}


def decisions(panels):
    def passes(k):
        return all(min(z['ci']['0.975'][0],z['worst_deletion'])>0
                   for z in (panels[s+'_date']['groups'][k] for s in net.SIZES))
    return dict(all=passes('all'),tilt=passes('uniform_blend880') and passes('reverse_blend880'),
                auxiliary=passes('median_blend880'))


def assess(key,rows,labels,p,y,prior_pin,date_leaders):
    third = 'experiment' if key.endswith('experiment') else 'date'
    names,ix = old.mix(labels)
    roster = fields(ix)
    tags,deleted = old.omissions(rows,third)
    nd = len(tags)
    w = np.empty((nd+2048,len(rows)))
    w[:nd] = deleted
    del deleted
    used = nd
    for block in old.draws(rows,third,2048):
        w[used:used+len(block)] = block
        used += len(block)
    w = w[:used]
    points,best,winners = old.evaluate(p,y,w,ix,roster)
    prior = old.DEST/(key+'.npz')
    assert net.digest(prior)==prior_pin
    pos = {k:i for i,k in enumerate(names)}
    with np.load(prior) as z:
        ids = np.array([pos[n] for n in z['names']])
        assert len(ids)==29891 and set(ids)==set(roster['previous'])
        np.testing.assert_allclose(points[ids],z['mae'],rtol=0.,atol=2.e-10)
    leaders = dict(previous_winner=int(winners[0,3]),expanded_winner=int(winners[0,0]))
    if key.endswith('_date'):
        date_leaders.update({'date_'+k:i for k,i in leaders.items()})
    fixed = {**leaders,**date_leaders,**{k:pos[k] for k in ['nci','recovery',*METHODS[:-1]]}}
    a,b = ix[[*fixed.values(),-1]].T
    errors = abs(.5*(p[:,a]+p[:,b])-y[:,None])
    contrasts = errors[:,:-1]-errors[:,[-1]]
    gains = np.column_stack([best-w@errors[:,[-1]],w@contrasts])
    del w
    long = np.vstack([block@contrasts for block in old.draws(rows,third,32768)])
    keys = [*roster,*fixed]
    out = dict(wells=len(rows),pairs=rows.pair.nunique(),mae=points[-1],
               rank=int(1+(points[:-1]<points[-1]).sum()),draws=used-nd,fixed_draws=len(long),groups={})
    for j,(k,i) in enumerate(zip(keys,[*winners[0],*fixed.values()],strict=True)):
        d = gains[:,j]
        info = dict(winner=names[i],mae=points[i],gain=d[0],pct=100*d[0]/points[i],
                    ci=old.stats(d[nd:]),worst_deletion=d[1:nd].min(),negative=int((d[1:nd]<=0).sum()))
        if k in fixed:
            info['fixed_ci'] = old.stats(long[:,j-len(roster)])
        out['groups'][k] = info
    if key.endswith('_date'):
        i,j = ix[leaders['previous_winner']]
        out['contributions'] = contributions(rows,.5*(p[:,i]+p[:,j]),p[:,-1],y)
        np.testing.assert_allclose(sum(r['contribution'] for r in out['contributions'].values()),
                                   out['groups']['previous']['gain'],rtol=0.,atol=1.e-10)
    np.savez_compressed(OUT/'scores'/(key+'.npz'),names=names,mae=points,groups=keys,
                        omissions=tags,gains=gains,winners=winners,fixed_draws=long)
    print(key,out['mae'],out['rank'],out['groups']['all'],flush=True)
    return out


def main(pin):
    banks = load(pin)
    folder = OUT/'scores'
    folder.mkdir()
    assert net.digest(old.DEST/'summary.json')==PREVIOUS
    prior = json.loads((old.DEST/'summary.json').read_text())
    assert prior['issued']==PARENT and prior['outcomes']==old.SCORED
    reader = net.release('nci_unmeasured_scored',old.SCORED,manifest='release.sha256')
    panels = {}
    for site in ('FG','FF'):
        rows,labels,p = banks[site]
        with np.load(reader('held/'+site+'_outcomes.npz')) as z:
            np.testing.assert_array_equal(z['ids'],rows.center)
            y = z['values']
        assert y.shape==(len(rows),) and np.isfinite(y).all()
        single = rows.groupby('pair').line.transform('nunique').to_numpy()==1
        leaders = {}
        complete = np.ones(len(y),bool)
        for view,mask in zip(('date','experiment','single','multiple'),(complete,complete,single,~single),strict=True):
            key = site+'_'+view
            panels[key] = assess(key,rows[mask],labels,p[mask],y[mask],prior['files'][key+'.npz'],leaders)
    files = {k+'.npz':net.digest(folder/(k+'.npz')) for k in panels}
    summary = dict(study=881,issued=pin,parent=PARENT,previous=PREVIOUS,plan=PLAN,
                   code=net.digest(Path(__file__)),outcomes=old.SCORED,files=files,
                   panels=panels,passed=decisions(panels))
    dest = folder/'summary.json'
    dest.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(net.digest(dest))


if __name__=='__main__':
    main(sys.argv[1])
