"""986. Joint assessment of probability accuracy and division review workload."""
import itertools
import json
import sys
import numpy as np
from scripts import systems_division_duel as m
from scripts import systems_division_trust_score as prior
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as old
from scripts import systems_division_alerts as alerts

OUT = m.HOME/'assessment'
ALERTS = '956d284e11a853c3cf60c4f86df235961201ace299136bd2f3726fc63e64c126'


def earlier(rel):
    return b.checked(alerts.HOME/rel,b.manifest(alerts.HOME/'SHA256SUMS',ALERTS)[rel])


def roster(names):
    previous,original = prior.roster(names[:348])
    b.require(names[348:]==['trust_cell',*m.NAMES[:-1]] and len(set(names))==361,'Roster')
    labels = names+[a+'+'+c for a,c in itertools.combinations(names,2)]
    index = {k:i for i,k in enumerate(labels)}
    groups = dict(full=np.arange(len(labels)),singles=np.arange(len(names)),
                  original=np.arange(26),public=np.arange(24,26))
    for k,j in original.items():
        if k.startswith('history') or k=='local':
            groups[k] = np.array([index[previous[i]] for i in j])
    groups['history981'] = np.array([index[label] for label in previous]+[348])
    b.require(len(labels)==len(index)==65341 and len(groups['history981'])==60727,'Field size')
    return labels,groups


def minima(loss,groups):
    """Prior fields are nested. Only scan newly added competitors at each stage."""
    lowest = {}
    reached = np.zeros(loss.shape[1],bool)
    running = np.full(len(loss),np.inf)
    for k,indices in groups.items():
        if not k.startswith('history'):
            lowest[k] = loss.min(1) if k=='full' else loss[:,indices].min(1)
            continue
        cols = np.asarray(indices)
        b.require(reached[cols].sum()==reached.sum(),'Missing earlier rivals')
        new = cols[~reached[cols]]
        running = np.minimum(running,loss[:,new].min(1))
        reached[new] = True
        lowest[k] = running
    return lowest


def compare(names,labels,groups,loss,own,chance):
    weights,mass = old.draws(len(own))
    def reduce(table):
        return np.column_stack([table[:,:len(names)],*minima(table,groups).values()])
    leave = reduce((loss.sum(0)-loss)/(len(own)-1))
    omit = np.column_stack([leave,(chance.sum()-chance)/(len(own)-1)])
    omit -= ((own.sum()-own)/(len(own)-1))[:,None]
    sampled = np.vstack([reduce(weights[i:i+192]@loss) for i in range(0,len(weights),192)])
    sampled = np.column_stack([sampled,weights@chance])
    errors,point = weights@own,loss.mean(0)
    contrasts = {}
    for j,key in enumerate([*names,*groups,'assignment']):
        if key=='assignment':
            winner,base = key,chance.mean()
        else:
            ix = groups[key] if key in groups else np.array([j])
            col = ix[point[ix].argmin()]
            winner,base = labels[col],point[col]
        rival = sampled[:,j]
        delta,gain = rival-errors,base-own.mean()
        zero = int(mass[rival<=0].sum())
        contrasts[key] = dict(winner=winner,brier=base,gain=gain,pct=100*gain/base,
                              absolute=old.limits(delta,mass),relative=None if zero else old.limits(100*delta/rival,mass),
                              undefined=zero,omission=[omit[:,j].min(),omit[:,j].max()])
    info = dict(comparisons=contrasts,nominee=own.mean(),draws=int(mass.sum()),rivals=len(labels),
                rank=1+int(np.count_nonzero(point<own.mean())),ties=int(np.count_nonzero(point==own.mean())))
    return info,omit


def workload(site,f,h,lag,names,p,own,labels,groups):
    units,idx,counts = np.unique(f,return_inverse=True,return_counts=True)
    y = lag>0
    events = np.bincount(idx[y],minlength=len(counts))
    budget,chance,found = alerts.tally(idx,h,y,np.c_[p,own])
    prev = b.load(earlier(site+'.npz'))
    for k,v in [('units',units),('counts',counts),('events',events),('alerts',budget)]:
        np.testing.assert_equal(prev[k],v)
    np.testing.assert_allclose(prev['chance'],chance,atol=1.e-12,rtol=0.)
    np.testing.assert_equal(prev['labels'],np.asarray(labels)[groups['history981']])
    np.testing.assert_allclose(found[:,groups['history981']],prev['found'],atol=1.e-10,rtol=0.)
    rivals = {k:groups[k] for k in ('full','singles','original','public','local','history981')}
    keys = labels+['duel_joint']
    comparison = alerts.compare(names,rivals,keys,found,counts,chance)
    path = OUT/(site+'_alerts.npz')
    with path.open('xb') as out:
        np.savez(out,units=units,counts=counts,events=events,alerts=budget,chance=chance,
                 labels=keys,found=found)
    return dict(file=b.digest(path),decisions=len(lag),events=int(y.sum()),alerts=int(budget.sum()),
                detected=found[:,-1].sum(),rate=1000*np.mean(found[:,-1]/counts),comparisons=comparison)


def evaluate(site,issued):
    file = site+'.npz'
    packet = b.load(b.checked(m.HOME/file,issued['sites'][site]['file']))
    f,h,lag,names,p,inc,birth = prior.source(site,json.loads(m.previous('issued.json').read_text()))
    for k,j in [('field',f),('hour',h),('birth',birth),('names',m.NAMES)]:
        np.testing.assert_array_equal(packet[k],j)
    with np.load(m.previous(file)) as parent:
        np.testing.assert_equal(packet['key'],parent['key'])
    names += ['trust_cell',*m.NAMES[:-1]]
    labels,groups = roster(names)
    p = np.column_stack((p,inc,packet['pred'][:,:-1]))
    own = packet['pred'][:,-1]
    panels = {}
    for mask,use in [('all',np.ones(len(lag),bool)),('resolved',lag>=0)]:
        units = np.unique(f[use])
        y = lag[use]>0
        loss,candidate,chance = old.losses(f[use],h[use],y,p if mask=='all' else p[use],[own[use]])
        prev = b.load(m.previous(f'assessment/{site}_{mask}.npz'))
        np.testing.assert_equal(units,prev['units'])
        mapping = groups['history981']
        np.testing.assert_equal(np.asarray(labels)[mapping[:-1]],prev['labels'])
        gap = max(abs(loss[:,mapping[:-1]]-prev['loss']).max(),abs(loss[:,348]-prev['candidate']).max())
        b.require(gap<2.e-12,'981 recording error mismatch')
        info,omit = compare(names,labels,groups,loss,candidate,chance)
        info.update(n=len(y),events=int(y.sum()),interruptions=int((lag[use]<0).sum()),
                    units=len(units),historical_max_error=gap)
        panels[mask] = info
        with (OUT/f'{site}_{mask}.npz').open('xb') as stream:
            np.savez(stream,labels=labels,loss=loss,candidate=candidate,chance=chance,units=units,
                     omissions=omit,comparisons=list(info['comparisons']))
        print(site,mask,'rank',info['rank'],'gain %',info['comparisons']['full']['pct'],flush=True)
        del loss,prev
    review = workload(site,f,h,lag,names,p,own,labels,groups)
    print(site,'hits',review['detected'],'gain',review['comparisons']['full']['gain'],flush=True)
    return panels,review


def run(pin,release):
    m.freeze(pin)
    for path in [m.previous('assessment/scores.json'),earlier('scores.json')]:
        review = m.previous('verification.json') if path.parent.name=='assessment' else earlier('verification.json')
        b.checked(path,json.loads(review.read_bytes())['scores'])
    issued = json.loads(b.checked(m.HOME/'issued.json',release).read_text())
    b.require(issued['lock']==pin and list(issued['sites'])==list(b.SITES)
              and issued['study']==986 and issued['prior']==m.PRIOR,'Incomplete issuance')
    for site,entry in issued['sites'].items():
        b.checked(m.HOME/f'{site}.npz',entry['file'])
    OUT.mkdir()
    panels,reviews = {},{}
    for site in b.SITES:
        panels[site],reviews[site] = evaluate(site,issued)
    primary = [panels[site]['all']['comparisons'] for site in list(b.SITES)[:2]]
    passed = all(min(t['full']['absolute']['99375'][0],t['full']['omission'][0],
                     t['assignment']['absolute']['975'][0])>0 for t in primary)
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in primary)
              for k in ('pilot_support','trust_cell',*m.NAMES[:-1])}
    hit = all(reviews[s]['comparisons']['full']['bounds']['975'][0]>0 for s in list(b.SITES)[:2])
    joint = all(checks[k] for k in ('pilot_support','trust_cell',*m.NAMES[:7]))
    files = {path.name:b.digest(path) for path in sorted(OUT.glob('*.npz'))}
    record = dict(study=986,issued=release,lock=pin,files=files,panels=panels,reviews=reviews,
                  passed=passed,component_checks=checks,joint=joint,hit=hit)
    print('Scores',m.save(OUT/'scores.json',record),flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
