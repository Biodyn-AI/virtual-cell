"""Study 1040. Reuse 1036 recording errors without staging 549 large forecast columns."""
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
from scripts import division1040 as m
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as score

PREV = b.BASE/'2026-12-21-systems-division-direction'
SCORES = 'd55b7b895964fb65b61932647c157ee0a76f2830d87b5be1ed56c9e7ccbacc85'
REVIEW = '75c0c3da04607154253b9e0f626ebe77c5e8cfec4b97bb77c6cf4d08720b2d76'
ISSUED = '838ce2462ad8ab8387e10c528cf4a6897027f08a9650d45873d5194d5a958868'
OUT = m.HOME/'assessment'


def groups(labels):
    assert len(labels)==150426 and labels[24:26]==['tabicl','tabdpt']
    controls = m.NAMES[:-1]
    names = labels+['direction_joint',*controls]+[a+'+'+c for a,c in combinations(controls,2)]
    assert len(names)==len(set(names))==150463
    return names,dict(full=np.arange(150463),history1036=np.arange(150427),
                      singles=np.r_[0:548,150426:150435],public=np.arange(24,26),
                      original=np.arange(26),controls=np.arange(150427,150463),
                      refits=np.array([150427,150428,150435]))


def contrast(winner,base,own,rivals,errors,mass,omit):
    delta = rivals-errors
    zero = int(mass[rivals<=0].sum())
    return dict(winner=winner,brier=base,gain=base-own,pct=100*(base-own)/base if base>0 else None,
                undefined=zero,absolute=score.limits(delta,mass),
                relative=None if zero else score.limits(100*delta/rivals,mass),
                omission=[omit.min(),omit.max()])


def compare(prior,extras,own,chance,names,columns):
    n = len(own)
    draws,mass = score.draws(n)
    # Block the 150,426-column product. Only retained group minima and
    # individual scores are needed to reconstruct the paired intervals.
    def reduce(w):
        previous = w@prior
        new = w@extras
        earlier = np.minimum(previous.min(1),new[:,0])
        singles = np.column_stack((previous[:,:548],new[:,:9]))
        recent = new[:,1:].min(1)
        return np.column_stack((singles,np.minimum(earlier,recent),earlier,singles.min(1),
                                previous[:,24:26].min(1),previous[:,:26].min(1),recent,
                                new[:,[1,2,9]].min(1),w@chance))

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
    assert len(checks)==565
    return dict(comparisons=checks,nominee=own.mean(),draws=int(mass.sum()),rivals=len(names),
                rank=1+int((point<own.mean()).sum()),ties=int((point==own.mean()).sum())),omissions


def outcomes(site,packet):
    records = json.loads(b.previous('scored.json').read_text())['checks']['history_'+site]
    path, = [b.checked(b.BASE/p,pin) for p,pin in records['sources'].items() if p.endswith('/later.npz')]
    observed = b.load(path)
    for k in ('field','key'):
        np.testing.assert_equal(observed[k],packet[k])
    return observed['lag']


def evaluate(site,tag,packet,anchor,previous):
    f,h,p = packet['field'],packet['hour'],packet['pred']
    lag = outcomes(site,packet)
    use = lag>=0 if tag=='resolved' else np.ones(len(f),bool)
    units = np.unique(f[use])
    loss,own,chance = score.losses(f[use],h[use],lag[use]>0,p[use,:-1],[p[use,-1]])
    file = site+'_'+tag+'.npz'
    with np.load(b.checked(PREV/'assessment'/file,previous['files'][file])) as archive:
        np.testing.assert_equal(archive['units'],units)
        names,columns = groups(archive['labels'].tolist())
        prior = archive['loss']
        extras = np.column_stack((archive['candidate'],loss))
    info,omissions = compare(prior,extras,own,chance,names,columns)
    del prior
    assert abs(info['comparisons']['direction_joint']['brier']-previous['panels'][site][tag]['nominee'])<1e-13
    parts = []
    for group in units:
        ix = np.flatnonzero(use&(f==group))
        y = lag[ix]>0
        delta = (anchor[ix]-y)**2-(p[ix,-1]-y)**2
        parts.append((np.bincount(2*packet['birth'][ix].astype(int)+y,weights=delta,minlength=4)/len(ix)).tolist())
    assert abs(np.mean(parts,axis=0).sum()-info['comparisons']['paths_anchor']['gain'])<1e-13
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
    assert issued['lock']==pin and issued['study']==1040 and issued['names']==m.NAMES
    earlier = json.loads(b.checked(PREV/'assessment/scores.json',SCORES).read_bytes())
    audit = json.loads(b.checked(PREV/'verification.json',REVIEW).read_bytes())
    assert earlier['study']==audit['study']==1036 and earlier['issued']==ISSUED
    assert audit['scores']==SCORES and audit['decisions']
    anchor = json.loads(b.checked(m.PATHS/'issued.json',m.ANCHOR).read_bytes())
    OUT.mkdir()
    panels = {}
    for site in b.SITES:
        name = site+'.npz'
        packet = b.load(b.checked(m.HOME/name,issued['sites'][site]['file']))
        base = b.load(b.checked(m.PATHS/name,anchor['sites'][site]['file']))
        for key in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[key],base[key])
        np.testing.assert_equal(packet['names'],m.NAMES)
        p0 = base['pred'][:,list(base['names']).index('paths_anchor')]
        panels[site] = {tag:evaluate(site,tag,packet,p0,earlier) for tag in ('all','resolved')}
    primary = [panels[s]['all']['comparisons'] for s in ('Clemson20','Granada')]
    passed = all(min(c['full']['absolute']['99375'][0],c['full']['omission'][0],
                     c['assignment']['absolute']['975'][0])>0 for c in primary)
    checks = {k:all(c[k]['absolute']['975'][0]>0 for c in primary)
              for k in ['refits','paths_anchor',*m.NAMES[:-1]]}
    attribution = passed and all(checks[k] for k in ['refits','paths_anchor',m.NAMES[2],m.NAMES[7]])
    record = dict(study=1040,issued=release,lock=pin,assessment=assessment,prior=SCORES,
                  files={f.name:b.digest(f) for f in OUT.glob('*.npz')},panels=panels,
                  passed=passed,component_checks=checks,joint=attribution)
    print('Scores',m.save(OUT/'scores.json',record),flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
