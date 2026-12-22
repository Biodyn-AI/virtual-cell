"""1068. Paired division comparisons on all 150,685 alternatives."""
from itertools import combinations
import json
import sys
import numpy as np
from scripts import division1068 as m
from scripts import division1062_score as previous
from scripts.division1040_score import contrast,outcomes
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as score

PREV = previous.PREV
SCORES = '2916b12059cc394274fa93ce43f7a167a922cc3a7a5a7aa2f20f0f1ce5387e81'
REVIEW = 'd3cc8dbee555ebff225d3ad46da3b2b2961719c1d508e01e2c7313abd0ccda11'
OUT = m.HOME/'assessment'


def groups(labels):
    names,columns = previous.groups(labels)
    controls = m.NAMES[:-1]
    names += ['cadence1062',*controls]+[a+'+'+c for a,c in combinations(controls,2)]
    assert len(names)==len(set(names))==150685
    return names,dict(full=np.arange(150685),history1062=np.arange(150649),
                      singles=np.r_[columns['singles'],150648:150657],public=np.arange(24,26),
                      original=np.arange(26),controls=np.arange(150649,150685),
                      refits=np.array([150649,150650,150657]))


def compare(prior,extras,own,chance,names,columns):
    n = len(own)
    draws,mass = score.draws(n)
    minima = prior['base_minima']
    def reduce(w,base):
        previous = w@prior['base_singles']
        new = w@extras
        earlier = np.minimum(base,new[:,:223].min(1))
        singles = np.column_stack((previous[:,:548],new[:,:9],new[:,37:46],new[:,74:83],new[:,111:120],new[:,148:157],new[:,185:194],new[:,222:231]))
        recent = new[:,223:].min(1)
        return np.column_stack((singles,np.minimum(earlier,recent),earlier,singles.min(1),
                                previous[:,24:26].min(1),previous[:,:26].min(1),recent,
                                new[:,[223,224,231]].min(1),w@chance))

    leave = (1.-np.eye(n))/(n-1)
    omissions = reduce(leave,minima[1:n+1])-(leave@own)[:,None]
    sampled = np.vstack([reduce(draws[k:k+96],minima[n+1:][k:k+96]) for k in range(0,len(draws),96)])
    errors = draws@own
    point = np.r_[prior['base_points'],extras.mean(0)]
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
    assert len(checks)==619
    return dict(comparisons=checks,nominee=own.mean(),draws=int(mass.sum()),rivals=len(names),
                rank=1+int((point<own.mean()).sum()),ties=int((point==own.mean()).sum())),omissions,minima


def evaluate(site,tag,packet,prior,earlier,anchor):
    f,h,p = packet['field'],packet['hour'],packet['pred']
    lag = outcomes(site,packet)
    use = lag>=0 if tag=='resolved' else np.ones(len(f),bool)
    units = np.unique(f[use])
    loss,own,chance = score.losses(f[use],h[use],lag[use]>0,p[use,:-1],[p[use,-1]])
    file = site+'_'+tag+'.npz'
    names,columns = groups(prior)
    with np.load(b.checked(previous.OUT/file,earlier['files'][file])) as old:
        np.testing.assert_equal(old['units'],units)
        np.testing.assert_equal(old['labels'],names[150426:150648])
        extras = np.column_stack((old['extras'],old['candidate'],loss))
        prior = {k:old[k] for k in ('base_points','base_singles','base_minima')}
    info,omissions,minima = compare(prior,extras,own,chance,names,columns)
    base_points,base_singles = prior['base_points'],prior['base_singles']
    del prior
    assert abs(info['comparisons']['cadence1062']['brier']-earlier['panels'][site][tag]['nominee'])<1e-13
    # Separate predictions below and above the envelope. Their sum recovers
    # the exact gain over clipping, including the unequal recording sizes.
    departures = np.zeros((2,3))
    parts = []
    for group in units:
        ix = np.flatnonzero(use&(f==group))
        y = lag[ix]>0
        q,clip = p[ix,-1],p[ix,-2]
        for j,mask in enumerate((q<clip,q>clip)):
            difference = ((clip[mask]-y[mask])**2-(q[mask]-y[mask])**2).sum()
            departures[j] += [mask.sum(),y[mask].sum(),difference/(len(units)*len(ix))]
        delta = (anchor[ix]-y)**2-(p[ix,-1]-y)**2
        parts.append((np.bincount(2*packet['birth'][ix].astype(int)+y,weights=delta,minlength=4)/len(ix)).tolist())
    assert abs(np.mean(parts,axis=0).sum()-info['comparisons']['link1058_position']['gain'])<1e-13
    assert abs(departures[:,2].sum()-info['comparisons']['pairs1068_clip']['gain'])<1.e-13
    info.update(departures=departures.tolist(),n=int(use.sum()),events=int((lag[use]>0).sum()),interruptions=int((lag[use]<0).sum()),
                units=len(units),birth_event_parts=parts)
    with (OUT/file).open('xb') as stream:
        np.savez(stream,units=units,extras=extras,candidate=own,chance=chance,omissions=omissions,
                 base_points=base_points,base_singles=base_singles,base_minima=minima,
                 comparisons=list(info['comparisons']),labels=names[150426:])
    print(site,tag,'rank',info['rank'],'gain %',info['comparisons']['full']['pct'],flush=True)
    return info


def run(pin,release,assessment):
    m.freeze('frozen',pin)
    m.freeze('assessment',assessment)
    issued = json.loads(b.checked(m.HOME/'issued.json',release).read_bytes())
    b.checked(m.HOME/'model.npz',issued['model'])
    assert issued['lock']==pin and issued['study']==1068 and issued['names']==m.NAMES
    earlier = json.loads(b.checked(previous.OUT/'scores.json',SCORES).read_bytes())
    audit = json.loads(b.checked(previous.m.HOME/'verification.json',REVIEW).read_bytes())
    assert earlier['study']==audit['study']==1062 and earlier['issued']=='8893158d8176c5c5790adf7b4b8eb2788d834e9286ada40cbebf31cb2e21876f'
    assert audit['scores']==SCORES and audit['decisions']
    prior = json.loads(b.checked(PREV/'assessment/scores.json',previous.previous.previous.previous.previous.previous.SCORES).read_bytes())
    assert earlier['prior']==previous.SCORES
    key = 'Clemson20_all.npz'
    with np.load(b.checked(PREV/'assessment'/key,prior['files'][key])) as f:
        prior = f['labels'].tolist()
    prior_issue = json.loads(b.checked(m.origin.HOME/'issued.json',m.BANK[1058]).read_bytes())
    OUT.mkdir()
    panels = {}
    for site in b.SITES:
        name = site+'.npz'
        packet = b.load(b.checked(m.HOME/name,issued['sites'][site]['file']))
        np.testing.assert_equal(packet['names'],m.NAMES)
        start = b.load(b.checked(m.origin.HOME/name,prior_issue['sites'][site]['file']))
        for key in ('hour','field','birth','key'):
            np.testing.assert_equal(packet[key],start[key])
        anchor = start['pred'][:,list(start['names']).index('link1058_position')]
        panels[site] = {tag:evaluate(site,tag,packet,prior,earlier,anchor) for tag in ('all','resolved')}
    primary = [panels[s]['all']['comparisons'] for s in ('Clemson20','Granada')]
    passed = all(min(c['full']['absolute']['99375'][0],c['full']['omission'][0],
                     c['assignment']['absolute']['975'][0])>0 for c in primary)
    checks = {k:all(c[k]['absolute']['975'][0]>0 for c in primary)
              for k in ['refits','link1058_position',*m.NAMES[:-1]]}
    attribution = passed and all(checks[k] for k in ['refits','link1058_position',m.NAMES[0],m.NAMES[1],m.NAMES[3],m.NAMES[4],m.NAMES[6],m.NAMES[7]])
    record = dict(study=1068,issued=release,lock=pin,assessment=assessment,prior=SCORES,
                  files={f.name:b.digest(f) for f in OUT.glob('*.npz')},panels=panels,
                  passed=passed,component_checks=checks,joint=attribution)
    print('Scores',m.old.save(OUT/'scores.json',record),flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
