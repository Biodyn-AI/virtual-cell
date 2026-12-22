"""1042. Paired division comparisons on all 150,500 alternatives."""
from itertools import combinations
import json
import sys
import numpy as np
from scripts import division1042 as m
from scripts import division1040_score as previous
from scripts.division1040_score import contrast,outcomes
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as score

PREV = previous.PREV
SCORES = '4fe5dcad6459388accf18929090f74b5b9f95489365264c296888a3555c8532b'
REVIEW = 'af46cf884b5e5c9f9a4750379c9f034aeafb21d63ae2b9848132bc67f82cddf3'
OUT = m.HOME/'assessment'


def groups(labels):
    names,columns = previous.groups(labels)
    controls = m.NAMES[:-1]
    names += ['transition1040',*controls]+[a+'+'+c for a,c in combinations(controls,2)]
    assert len(names)==len(set(names))==150500
    return names,dict(full=np.arange(150500),history1040=np.arange(150464),
                      singles=np.r_[columns['singles'],150463:150472],public=np.arange(24,26),
                      original=np.arange(26),controls=np.arange(150464,150500),
                      refits=np.array([150464,150465,150472]))


def compare(prior,extras,own,chance,names,columns):
    n = len(own)
    draws,mass = score.draws(n)
    # Block the 150,426-column product. Only retained group minima and
    # individual scores are needed to reconstruct the paired intervals.
    def reduce(w):
        previous = w@prior
        new = w@extras
        earlier = np.minimum(previous.min(1),new[:,:38].min(1))
        singles = np.column_stack((previous[:,:548],new[:,:9],new[:,37:46]))
        recent = new[:,38:].min(1)
        return np.column_stack((singles,np.minimum(earlier,recent),earlier,singles.min(1),
                                previous[:,24:26].min(1),previous[:,:26].min(1),recent,
                                new[:,[38,39,46]].min(1),w@chance))

    leave = (1.-np.eye(n))/(n-1)
    omissions = np.vstack([reduce(leave[k:k+96]) for k in range(0,n,96)])-(leave@own)[:,None]
    sampled = np.vstack([reduce(draws[k:k+96]) for k in range(0,len(draws),96)])
    errors = draws@own
    point = np.r_[prior.mean(0),extras.mean(0)]
    keys = [names[i] for i in columns['singles']]+[*columns,'assignment']
    checks = {}
    for j,key in enumerate(keys):
        if key=='assignment':
            winner,base = key,chance.mean()
        else:
            if key in columns:
                indices = columns[key]
                idx = indices[point[indices].argmin()]
            else:
                idx = columns['singles'][j]
            winner,base = names[idx],point[idx]
        checks[key] = contrast(winner,base,own.mean(),sampled[:,j],errors,mass,omissions[:,j])
    assert len(checks)==574
    return dict(comparisons=checks,nominee=own.mean(),draws=int(mass.sum()),rivals=len(names),
                rank=1+int((point<own.mean()).sum()),ties=int((point==own.mean()).sum())),omissions


def evaluate(site,tag,packet,prior,earlier):
    f,h,p = packet['field'],packet['hour'],packet['pred']
    lag = outcomes(site,packet)
    use = lag>=0 if tag=='resolved' else np.ones(len(f),bool)
    units = np.unique(f[use])
    loss,own,chance = score.losses(f[use],h[use],lag[use]>0,p[use,:-1],[p[use,-1]])
    file = site+'_'+tag+'.npz'
    with np.load(b.checked(PREV/'assessment'/file,prior['files'][file])) as archive:
        np.testing.assert_equal(archive['units'],units)
        names,columns = groups(archive['labels'].tolist())
        prior = archive['loss']
    with np.load(b.checked(previous.OUT/file,earlier['files'][file])) as old:
        np.testing.assert_equal(old['units'],units)
        np.testing.assert_equal(old['labels'],names[150426:150463])
        extras = np.column_stack((old['extras'],old['candidate'],loss))
    anchor = p[:,1]
    info,omissions = compare(prior,extras,own,chance,names,columns)
    del prior
    assert abs(info['comparisons']['transition1040']['brier']-earlier['panels'][site][tag]['nominee'])<1e-13
    parts = []
    for group in units:
        ix = np.flatnonzero(use&(f==group))
        y = lag[ix]>0
        delta = (anchor[ix]-y)**2-(p[ix,-1]-y)**2
        parts.append((np.bincount(2*packet['birth'][ix].astype(int)+y,weights=delta,minlength=4)/len(ix)).tolist())
    assert abs(np.mean(parts,axis=0).sum()-info['comparisons']['crossover1042_start']['gain'])<1e-13
    info.update(n=int(use.sum()),events=int((lag[use]>0).sum()),interruptions=int((lag[use]<0).sum()),
                units=len(units),birth_event_parts=parts)
    with (OUT/file).open('xb') as stream:
        np.savez(stream,units=units,extras=extras,candidate=own,chance=chance,omissions=omissions,
                 comparisons=list(info['comparisons']),labels=names[150426:])
    print(site,tag,'rank',info['rank'],'gain %',info['comparisons']['full']['pct'],flush=True)
    return info


def run(pin,release,assessment):
    m.freeze('frozen',pin)
    m.freeze('assessment',assessment)
    issued = json.loads(b.checked(m.HOME/'issued.json',release).read_bytes())
    b.checked(m.HOME/'model.npz',issued['model'])
    assert issued['lock']==pin and issued['study']==1042 and issued['names']==m.NAMES
    earlier = json.loads(b.checked(previous.OUT/'scores.json',SCORES).read_bytes())
    audit = json.loads(b.checked(m.old.HOME/'verification.json',REVIEW).read_bytes())
    assert earlier['study']==audit['study']==1040 and earlier['issued']==m.ISSUED
    assert audit['scores']==SCORES and audit['decisions']
    prior = json.loads(b.checked(PREV/'assessment/scores.json',previous.SCORES).read_bytes())
    assert earlier['prior']==previous.SCORES
    OUT.mkdir()
    panels = {}
    for site in b.SITES:
        name = site+'.npz'
        packet = b.load(b.checked(m.HOME/name,issued['sites'][site]['file']))
        np.testing.assert_equal(packet['names'],m.NAMES)
        panels[site] = {tag:evaluate(site,tag,packet,prior,earlier) for tag in ('all','resolved')}
    primary = [panels[s]['all']['comparisons'] for s in ('Clemson20','Granada')]
    passed = all(min(c['full']['absolute']['99375'][0],c['full']['omission'][0],
                     c['assignment']['absolute']['975'][0])>0 for c in primary)
    checks = {k:all(c[k]['absolute']['975'][0]>0 for c in primary)
              for k in ['refits','transition1040_full',*m.NAMES[:-1]]}
    attribution = passed and all(checks[k] for k in ['refits','transition1040_full',m.NAMES[7]])
    record = dict(study=1042,issued=release,lock=pin,assessment=assessment,prior=SCORES,
                  files={f.name:b.digest(f) for f in OUT.glob('*.npz')},panels=panels,
                  passed=passed,component_checks=checks,joint=attribution)
    print('Scores',m.old.save(OUT/'scores.json',record),flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
