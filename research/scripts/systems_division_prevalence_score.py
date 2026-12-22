"""987. Reuse 986 recording loss calculations with the expanded field."""
import itertools
import json
import sys
import numpy as np
from scripts import systems_division_prevalence as m
from scripts import systems_division_duel_score as earlier
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as old
from scripts import systems_division_trust_score as source

OUT = m.HOME/'assessment'


def roster(names):
    previous,original = earlier.roster(names[:361])
    b.require(names[361:]==['duel_joint',*m.NAMES[:-1]] and len(set(names))==372,'Roster')
    labels = names+[a+'+'+c for a,c in itertools.combinations(names,2)]
    index = {k:i for i,k in enumerate(labels)}
    groups = dict(full=np.arange(len(labels)),singles=np.arange(len(names)))
    for k,j in original.items():
        if k not in groups:
            groups[k] = np.array([index[previous[i]] for i in j])
    groups['history986'] = np.array([index[label] for label in previous]+[361])
    b.require(len(labels)==len(index)==69378 and len(groups['history986'])==65342,'Field size')
    return labels,groups


def inputs(site,issued):
    file = site+'.npz'
    packet = b.load(b.checked(m.HOME/file,issued['sites'][site]['file']))
    f,h,lag,names,p,inc,birth = source.source(site,json.loads(m.parent.previous('issued.json').read_text()))
    parent = b.load(m.previous(file))
    for k,j in [('field',f),('hour',h),('birth',birth),('key',parent['key']),('names',m.NAMES),
                ('base',parent['pred'][:,-1])]:
        np.testing.assert_equal(packet[k],j)
    names += ['trust_cell',*m.parent.NAMES,*m.NAMES[:-1]]
    return f,h,lag,names,np.column_stack((p,inc,parent['pred'],packet['pred'][:,:-1])),packet['pred'][:,-1]


def evaluate(site,issued):
    f,h,lag,names,p,own = inputs(site,issued)
    labels,groups = roster(names)
    panels = {}
    for mask,use in [('all',np.ones(len(lag),bool)),('resolved',lag>=0)]:
        units = np.unique(f[use])
        y = lag[use]>0
        loss,candidate,chance = old.losses(f[use],h[use],y,p if mask=='all' else p[use],[own[use]])
        prev = b.load(m.previous(f'assessment/{site}_{mask}.npz'))
        np.testing.assert_equal(units,prev['units'])
        mapping = groups['history986']
        np.testing.assert_equal(np.asarray(labels)[mapping[:-1]],prev['labels'])
        gap = max(abs(loss[:,mapping[:-1]]-prev['loss']).max(),abs(loss[:,361]-prev['candidate']).max())
        b.require(gap<2.e-12,'986 recording error mismatch')
        info,omit = earlier.compare(names,labels,groups,loss,candidate,chance)
        info.update(n=len(y),events=int(y.sum()),interruptions=int((lag[use]<0).sum()),
                    units=len(units),historical_max_error=gap)
        panels[mask] = info
        with (OUT/f'{site}_{mask}.npz').open('xb') as stream:
            np.savez(stream,labels=labels,loss=loss,candidate=candidate,chance=chance,units=units,
                     omissions=omit,comparisons=list(info['comparisons']))
        print(site,mask,'rank',info['rank'],'gain %',info['comparisons']['full']['pct'],flush=True)
        del loss,prev
    return panels


def run(pin,release):
    m.freeze(pin)
    b.checked(m.previous('assessment/scores.json'),json.loads(m.previous('verification.json').read_text())['scores'])
    issued = json.loads(b.checked(m.HOME/'issued.json',release).read_text())
    b.require(issued['lock']==pin and list(issued['sites'])==list(b.SITES)
              and issued['study']==987 and issued['prior']==m.PRIOR,'Incomplete issuance')
    for site,entry in issued['sites'].items():
        b.checked(m.HOME/f'{site}.npz',entry['file'])
    OUT.mkdir()
    panels = {site:evaluate(site,issued) for site in b.SITES}
    primary = [panels[site]['all']['comparisons'] for site in list(b.SITES)[:2]]
    passed = all(min(t['full']['absolute']['99375'][0],t['full']['omission'][0],
                     t['assignment']['absolute']['975'][0])>0 for t in primary)
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in primary)
              for k in ('duel_joint',*m.NAMES[:-1])}
    joint = all(checks[k] for k in ('duel_joint',*m.NAMES[:5],'prevalence_mean'))
    files = {path.name:b.digest(path) for path in sorted(OUT.glob('*.npz'))}
    record = dict(study=987,issued=release,lock=pin,files=files,panels=panels,
                  passed=passed,component_checks=checks,joint=joint)
    print('Scores',m.save(OUT/'scores.json',record),flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
