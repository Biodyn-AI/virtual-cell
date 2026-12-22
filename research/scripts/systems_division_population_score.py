"""Evaluate the frozen population predictor alongside 987 and all pair averages."""
from pathlib import Path
import itertools
import json
import sys
import numpy as np
from scripts import systems_division_population as m
from scripts import systems_division_prevalence_score as prev
from scripts import systems_division_duel_score as earlier
from scripts import systems_division_alerts as alerts
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as old

OUT = m.HOME/'assessment'


def refits(labels):
    return np.array([labels.index(k) for k in ('population_alone','population_short',
                                               'population_alone+population_short')])


def roster(names):
    previous,original = prev.roster(names[:372])
    assert names[372:]==['prevalence_joint',*m.NAMES[:-1]] and len(set(names))==384
    labels = names+[a+'+'+c for a,c in itertools.combinations(names,2)]
    index = {k:i for i,k in enumerate(labels)}
    groups = dict(full=np.arange(len(labels)),singles=np.arange(len(names)))
    for k,j in original.items():
        if k not in groups:
            groups[k] = np.array([index[previous[i]] for i in j])
    groups['history987'] = np.array([index[label] for label in previous]+[372])
    groups['refits'] = refits(labels)
    assert len(labels)==len(index)==73920 and len(groups['history987'])==69379
    return labels,groups


def standalone(f,y,bank):
    # All three standalone networks use exactly the same examples and seeds.
    loss = np.vstack([((bank[f==unit]-y[f==unit,None])**2).mean(0) for unit in np.unique(f)])
    w,mass = old.draws(len(loss))
    comparisons = {}
    for j,key in enumerate(('alone','short'),1):
        gap = loss[:,j]-loss[:,0]
        comparisons[key] = dict(gain=gap.mean(),full=loss[:,0].mean(),rival=loss[:,j].mean(),
                                omissions=((gap.sum()-gap)/(len(loss)-1)).tolist(),
                                intervals=old.limits(w@gap,mass))
    return comparisons


def workload(site,f,h,lag,names,p,own,labels,groups):
    units,idx,counts = np.unique(f,return_inverse=True,return_counts=True)
    y = lag>0
    events = np.bincount(idx[y],minlength=len(counts))
    budget,chance,found = alerts.tally(idx,h,y,np.c_[p,own])
    before = b.load(m.prior.previous('assessment/'+site+'_alerts.npz'))
    for k,v in [('units',units),('counts',counts),('events',events),('alerts',budget)]:
        np.testing.assert_equal(before[k],v)
    np.testing.assert_equal(before['labels'],np.asarray(labels)[groups['history986']])
    np.testing.assert_allclose(found[:,groups['history986']],before['found'],atol=1.e-10,rtol=0.)
    rivals = {k:groups[k] for k in ('full','singles','original','public','local','history987','refits')}
    keys = labels+[m.NAMES[-1]]
    comparisons = alerts.compare(names,rivals,keys,found,counts,chance)
    path = OUT/(site+'_alerts.npz')
    with path.open('xb') as out:
        np.savez(out,units=units,counts=counts,events=events,alerts=budget,chance=chance,
                 labels=keys,found=found)
    return dict(file=b.digest(path),decisions=len(lag),events=int(y.sum()),alerts=int(budget.sum()),
                detected=found[:,-1].sum(),rate=1000*np.mean(found[:,-1]/counts),comparisons=comparisons)


def evaluate(site,issued):
    file = site+'.npz'
    packet = b.load(b.checked(m.HOME/file,issued['sites'][site]['file']))
    f,h,lag,names,p,inc = prev.inputs(site,json.loads(m.previous('issued.json').read_text()))
    parent = b.load(m.previous(file))
    for k,j in [('field',f),('hour',h),('birth',parent['birth']),('key',parent['key']),('names',m.NAMES)]:
        np.testing.assert_equal(packet[k],j)
    names += ['prevalence_joint',*m.NAMES[:-1]]
    labels,groups = roster(names)
    p = np.column_stack((p,inc,packet['pred'][:,:-1]))
    own = packet['pred'][:,-1]
    panels = {}
    for mask,use in [('all',np.ones(len(lag),bool)),('resolved',lag>=0)]:
        units = np.unique(f[use])
        y = lag[use]>0
        loss,candidate,chance = old.losses(f[use],h[use],y,p if mask=='all' else p[use],[own[use]])
        prior = b.load(m.previous(f'assessment/{site}_{mask}.npz'))
        np.testing.assert_equal(units,prior['units'])
        mapping = groups['history987']
        np.testing.assert_equal(np.asarray(labels)[mapping[:-1]],prior['labels'])
        gap = max(abs(loss[:,mapping[:-1]]-prior['loss']).max(),abs(loss[:,372]-prior['candidate']).max())
        assert gap<2.e-12
        info,omit = earlier.compare(names,labels,groups,loss,candidate,chance)
        info.update(n=len(y),events=int(y.sum()),interruptions=int((lag[use]<0).sum()),
                    units=len(units),historical_max_error=gap,raw=standalone(f[use],y,p[use,-3:]))
        panels[mask] = info
        with (OUT/f'{site}_{mask}.npz').open('xb') as stream:
            np.savez(stream,labels=labels,loss=loss,candidate=candidate,chance=chance,units=units,
                     omissions=omit,comparisons=list(info['comparisons']))
        print(site,mask,'rank',info['rank'],'gain %',info['comparisons']['full']['pct'],flush=True)
        del loss,prior
    review = workload(site,f,h,lag,names,p,own,labels,groups)
    print(site,'hits',review['detected'],'gain',review['comparisons']['full']['gain'],flush=True)
    return panels,review


def run(pin,release,assessment):
    m.freeze(pin)
    for rel,value in b.manifest(m.HOME/'assessment.sha256',assessment).items():
        b.checked(m.HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    b.checked(m.previous('assessment/scores.json'),json.loads(m.previous('verification.json').read_text())['scores'])
    issued = json.loads(b.checked(m.HOME/'issued.json',release).read_text())
    assert issued['lock']==pin and list(issued['sites'])==list(b.SITES)
    assert issued['study']==994 and issued['prior']==m.PRIOR
    for name,value in issued['files'].items():
        b.checked(m.HOME/name,value)
    OUT.mkdir()
    panels,reviews = {},{}
    for site in b.SITES:
        panels[site],reviews[site] = evaluate(site,issued)
    primary = [panels[site]['all']['comparisons'] for site in list(b.SITES)[:2]]
    passed = all(min(t['full']['absolute']['99375'][0],t['full']['omission'][0],
                     t['assignment']['absolute']['975'][0])>0 for t in primary)
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in primary) for k in m.NAMES[:-1]}
    joint = all(checks['population_'+k] for k in ('alone','short','rotate','memory','anchor'))
    hit = all(reviews[s]['comparisons']['full']['bounds']['975'][0]>0 for s in list(b.SITES)[:2])
    files = {path.name:b.digest(path) for path in sorted(OUT.glob('*.npz'))}
    record = dict(study=994,issued=release,lock=pin,assessment=assessment,files=files,panels=panels,
                  reviews=reviews,passed=passed,component_checks=checks,joint=joint,hit=hit)
    print('Scores',m.save(OUT/'scores.json',record),flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
