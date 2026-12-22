"""982. Check fixed-workload detections and replay every recording comparison."""
import json
import sys

import numpy as np

from scripts import systems_division_renewal_verify as ref

if not __debug__:
    raise RuntimeError('Assertions required')


def hits(scores,events,k):
    """Select k cells per row of scores, sharing unused slots at the exact cutoff."""
    assert scores.shape[1]==len(events) and 0<k<=len(events) and np.isfinite(scores).all()
    cutoff = np.partition(scores,-k,axis=1)[:, -k, None]
    above,tied = scores>cutoff,scores==cutoff
    share = (k-above.sum(1))/tied.sum(1)
    assert np.all((share>0)&(share<=1))
    return above[:,events].sum(1)+share*tied[:,events].sum(1)


def count_images(field,hour,lag,p,own,pairs):
    units,idx,counts = np.unique(field,return_inverse=True,return_counts=True)
    found = np.zeros((len(units),p.shape[1]+len(pairs)+1))
    alerts = np.zeros(len(units),int)
    chance = np.zeros(len(units))
    left,right = np.array(pairs,dtype=int).reshape(-1,2).T
    order = np.lexsort((hour,idx))
    edges = np.flatnonzero((np.diff(idx[order])!=0)|(np.diff(hour[order])!=0))+1
    for rows in np.split(order,edges):
        recording = idx[rows[0]]
        k = (len(rows)+19)//20
        events = lag[rows]>0
        individual = p[rows].T
        joint = (individual[left]+individual[right])/2
        scores = np.vstack((individual,joint,own[rows]))
        found[recording] += hits(scores,events,k)
        alerts[recording] += k
        chance[recording] += events.sum()*k/len(rows)
    return dict(units=units,counts=counts,events=np.bincount(idx[lag>0],minlength=len(units)),
                alerts=alerts,chance=chance,found=found)


def pair_sample(rates,groups,width,size=80):
    selected = set(np.linspace(width,len(rates)-1,size,dtype=int))
    for columns in groups.values():
        leaders = columns[np.abs(rates[columns]-rates[columns].max())<1.e-10]
        selected.update(i for i in leaders if i>=width)
    return sorted(map(int,selected))


def reselect(found,counts,chance,groups,width):
    """Combine whole recordings. The last column is never a potential winner."""
    n = len(counts)
    if n==275:
        samples = np.random.default_rng(876).multinomial(n,np.full(n,1/n),16384)/n
        mass = np.ones(16384,int)
    else:
        assert 1<n<=7
        samples,mass = ref.exact_counts(n)
        assert mass.sum()==n**n
    weights = np.vstack((np.full(n,1/n),(1.-np.eye(n))/(n-1),samples))
    rates = 1000*found/counts[:,None]
    uniform = 1000*chance/counts
    gains = np.empty((len(weights),width+len(groups)+1))
    # Restrict temporary arrays while letting each resample choose its own leaders.
    for start in range(0,len(weights),192):
        take = slice(start,start+192)
        w = weights[take]
        scores = (rates.T@w.T).T
        best = [scores[:,cols].max(1) for cols in groups.values()]
        rivals = np.column_stack((scores[:,:width],*best,w@uniform))
        gains[take] = scores[:,[-1]]-rivals
    return gains[0],gains[1:n+1],gains[n+1:],mass


def limits(values,mass):
    # Direct expansion for the small exact populations, including repeated ties.
    return ref.intervals(np.repeat(values,mass))


def roster(names,prior):
    assert len(set(names))==len(names)==348 and names[24:26]==['tabicl','tabdpt']
    labels,groups = prior.roster(names)
    pairs = [(i,j) for i in range(len(names)) for j in range(i+1,len(names))]
    assert labels==names+[names[i]+'+'+names[j] for i,j in pairs]
    borrowed = {'pooled_shared','pooled_flat','pooled_recent','blend_flat','blend_recent',
                'pooled_boost','blend_boost','shared_motion'}
    borrowed.update(names[names.index('unrestricted_age'):names.index('truncated_age')+1])
    borrowed.update(set(names[names.index('hist_shared'):])-{'ctx_phase','recal_local',
        'pilot_local','jump_local','surprise_local','neighborhood_local',
        'cardinality_independent','cardinality_direct'})
    local = [i for i,k in enumerate(labels) if not borrowed.intersection(k.split('+'))]
    expected = dict(full=np.arange(60726),singles=np.arange(348),public=np.arange(24,26),
                    local=np.array(local),original=np.arange(26))
    for group,columns in expected.items():
        np.testing.assert_array_equal(columns,np.arange(len(labels))[groups[group]])
    return labels+['trust_cell'],pairs,expected


def compare(info,saved,names,labels,groups):
    found,counts,chance = (saved[k] for k in ('found','counts','chance'))
    point,drops,draws,mass = reselect(found,counts,chance,groups,len(names))
    rates = 1000*(found/counts[:,None]).mean(0)
    detected = found.sum(0)
    keys = [*names,*groups,'assignment']
    assert set(keys)==set(info['comparisons'])
    assert info['decisions']==counts.sum() and info['events']==saved['events'].sum()
    assert info['alerts']==saved['alerts'].sum()
    errors = [abs(info['detected']-detected[-1]),abs(info['rate']-rates[-1])]
    index = {name:i for i,name in enumerate(labels)}
    for j,key in enumerate(keys):
        item = info['comparisons'][key]
        winner = item['winner']
        if key=='assignment':
            assert winner==key
            hits_total,rate = chance.sum(),1000*np.mean(chance/counts)
        else:
            col = index[winner]
            possible = groups[key] if key in groups else [index[key]]
            assert col in possible
            hits_total,rate = detected[col],rates[col]
            errors.append(abs(rate-rates[possible].max()))
        assert np.shape(item['omissions'])==(len(counts),)
        errors.extend([abs(item['detected']-hits_total),abs(item['rate']-rate),
                       abs(item['gain']-point[j]),np.max(np.abs(drops[:,j]-item['omissions']))])
        expected = limits(draws[:,j],mass)
        assert set(item['bounds'])==set(expected)
        for tag,pair in expected.items():
            assert np.shape(item['bounds'][tag])==(2,)
            errors.append(np.max(np.abs(pair-item['bounds'][tag])))
    worst = float(np.max(errors))
    assert worst<1.e-9, worst
    return dict(contrasts=len(keys),omissions=len(keys)*len(counts),draws=int(mass.sum()),
                max_comparison_error=worst)


def check_prior(prior,labels,replay):
    fixed = prior['matched']['fixed']
    ordered = ['trust_cell','memory_joint',prior['comparisons']['history978']['winner']]
    totals = replay['found'].sum(0)[[labels.index(key) for key in ordered]]
    assert replay['alerts'].sum()==fixed['alerts']
    np.testing.assert_allclose(totals,fixed['found'],rtol=0.,atol=1.e-10)


def panel(m,site,info,issued,prior):
    saved = m.b.load(ref.pinned(m.HOME/(site+'.npz'),info['file']))
    field,hour,lag,names,p,own,_ = m.prior.source(site,issued)
    assert (len(lag),len(np.unique(field)))==m.b.SITES[site]
    labels,pairs,groups = roster(names,m.prior)
    np.testing.assert_array_equal(saved['labels'],labels)
    counts,found = saved['counts'],saved['found']
    assert found.shape==(len(counts),len(labels)) and np.all(counts>0)
    assert np.all(found>=0) and np.all(found<=np.minimum(saved['events'],saved['alerts'])[:,None]+1.e-9)
    rates = (found[:,:-1]/counts[:,None]).mean(0)*1000
    selected = pair_sample(rates,groups,len(names))
    historical = labels.index(prior['comparisons']['history978']['winner'])
    if historical>=len(names) and historical not in selected:
        selected.append(historical)
    checked = [*range(len(names)),*selected,len(labels)-1]
    replay = count_images(field,hour,lag,p,own,[pairs[i-len(names)] for i in selected])
    del p
    check_prior(prior,[labels[i] for i in checked],replay)
    for key in ('units','counts','alerts','events'):
        np.testing.assert_array_equal(saved[key],replay[key])
    np.testing.assert_allclose(saved['chance'],replay['chance'],rtol=0.,atol=1.e-10)
    gap = float(np.max(np.abs(found[:,checked]-replay['found'])))
    assert gap<1.e-10, gap
    return dict(labels=len(labels),individuals=len(names)+1,pair_columns=selected,
                max_recording_error=gap,**compare(info,saved,names,labels,groups))


def verify(pin):
    from scripts import systems_division_alerts as m
    report = json.loads(ref.pinned(m.HOME/'scores.json',pin).read_text())
    m.freeze(report['lock'])
    issued = json.loads(m.previous('issued.json').read_text())
    earlier = json.loads(m.previous('assessment/scores.json').read_text())
    assert report['study']==982 and issued['study']==earlier['study']==981
    assert set(report['sites'])==set(issued['sites'])==set(m.b.SITES)
    records = {}
    for site in m.b.SITES:
        records[site] = panel(m,site,report['sites'][site],issued,earlier['panels'][site]['all'])
        print(site,'checked pairs',len(records[site]['pair_columns']),flush=True)
    review = dict(study=982,scores=pin,sites=records)
    print('Verified',m.save(m.HOME/'verification.json',review),flush=True)


if __name__=='__main__':
    verify(*sys.argv[1:])
