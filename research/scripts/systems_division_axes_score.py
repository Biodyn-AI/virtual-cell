"""1021. Compare directional shrinkage with every earlier division method and matched refits."""
from pathlib import Path
import itertools
import json
import sys
import numpy as np

from scripts import systems_division_axes as m
from scripts import systems_division_robust_score as old_score
from scripts import systems_division_duel_score as earlier
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as old
from scripts.systems_division_pilot import previous

OUT = m.HOME/'assessment'
SCORES = m.SCORES


def extend(names,before,original):
    assert names[482:]==['robust_joint',*m.NAMES[:-1]]
    labels = names+[a+'+'+c for a,c in itertools.combinations(names,2)]
    index = {k:i for i,k in enumerate(labels)}
    assert len(labels)==len(index)==121771
    groups = dict(full=np.arange(len(labels)),singles=np.arange(len(names)))
    prior = np.array([index[key] for key in before])
    for key,cols in original.items():
        if key not in groups and key!='refits':
            groups[key] = prior[cols]
    groups['history1017'] = np.r_[prior,482]
    groups['refits'] = np.array([483,484,index['axes_isotropic+axes_perpendicular']])
    return labels,groups


def history(site,source):
    parent,nested = source
    name = site+'.npz'
    packet = b.load(b.checked(m.parent.HOME/name,parent['sites'][site]['file']))
    f,h,lag,names,bank,residual,before = old_score.history(site,nested)
    for k in ('field','hour','birth','key'):
        np.testing.assert_equal(packet[k],residual[k])
    np.testing.assert_equal(packet['names'],m.parent.NAMES)
    names += packet['names'].tolist()
    previous = old_score.extend(names[:-1],*before)
    return f,h,lag,names,np.column_stack((bank,packet['pred'])),packet,previous


def evaluate(site,issued,source,prior):
    file = site+'.npz'
    packet = b.load(b.checked(m.HOME/file,issued['sites'][site]['file']))
    f,h,lag,names,bank,residual,before = history(site,source)
    for k in ('field','hour','key','birth'):
        np.testing.assert_equal(packet[k],residual[k])
    np.testing.assert_equal(packet['names'],m.NAMES)
    names += list(m.NAMES[:-1])
    labels,groups = extend(names,*before)
    p = np.column_stack((bank,packet['pred'][:,:-1]))
    phase = b.load(previous(file))['phase']
    np.testing.assert_allclose(phase[-len(f):],p[:,names.index('phase_anchor')],atol=2.e-12,rtol=0.)
    del bank
    own = packet['pred'][:,-1]
    panels = {}
    for mask,use in [('all',np.ones(len(lag),bool)),('resolved',lag>=0)]:
        units = np.unique(f[use])
        y = lag[use]>0
        loss,candidate,chance = old.losses(f[use],h[use],y,p if mask=='all' else p[use],[own[use]])
        name = f'{site}_{mask}.npz'
        saved = b.load(b.checked(old_score.OUT/name,prior['files'][name]))
        np.testing.assert_equal(units,saved['units'])
        mapping = groups['history1017']
        np.testing.assert_equal(np.asarray(labels)[mapping[:-1]],saved['labels'])
        gap = max(abs(loss[:,mapping[:-1]]-saved['loss']).max(),abs(loss[:,482]-saved['candidate']).max())
        assert gap<2.e-12
        info,omit = earlier.compare(names,labels,groups,loss,candidate,chance)
        info.update(n=len(y),events=int(y.sum()),interruptions=int((lag[use]<0).sum()),
                    units=len(units),historical_max_error=gap)
        panels[mask] = info
        with (OUT/name).open('xb') as stream:
            np.savez(stream,labels=labels,loss=loss,candidate=candidate,chance=chance,units=units,
                     omissions=omit,comparisons=list(info['comparisons']))
        print(site,mask,'rank',info['rank'],'gain %',info['comparisons']['full']['pct'],flush=True)
        del loss,saved
    return panels


CONTRIBUTION = ('refits','axes_unprojected','axes_direct','axes_shared','axes_separate',
                'axes_rotate','transfer_joint')


def decisions(primary):
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in primary) for k in set(CONTRIBUTION)|set(m.NAMES[:-1])}
    return dict(sorted(checks.items())),all(checks[k] for k in CONTRIBUTION)


def run(pin,release,assessment):
    parent = m.freeze(pin)
    clock = m.parent.freeze(parent['lock'])
    spatial = m.parent.parent.freeze(clock['lock'])
    transfer = m.parent.parent.parent.freeze(spatial['lock'])
    # The call above authenticates the whole chain. Retrieve its receipts in order.
    chain = []
    module = m.parent.parent.parent.parent
    for _ in range(6):
        chain.append(json.loads(b.checked(module.parent.HOME/'issued.json',module.PRIOR).read_text()))
        module = module.parent
    mature,intermediate,analogue,reg,environment,network = chain
    nested = intermediate,(analogue,(reg,(environment,network)))
    source = parent,(clock,(spatial,(transfer,(mature,nested))))
    for rel,value in b.manifest(m.HOME/'assessment.sha256',assessment).items():
        b.checked(m.HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    prior = json.loads(b.checked(old_score.OUT/'scores.json',SCORES).read_text())
    issued = json.loads(b.checked(m.HOME/'issued.json',release).read_text())
    assert issued['lock']==pin and list(issued['sites'])==list(b.SITES)
    assert issued['study']==1021 and issued['prior']==prior['issued']==m.PRIOR
    for site,entry in issued['sites'].items():
        b.checked(m.HOME/f'{site}.npz',entry['file'])
    OUT.mkdir()
    panels = {site:evaluate(site,issued,source,prior) for site in b.SITES}
    primary = [panels[site]['all']['comparisons'] for site in list(b.SITES)[:2]]
    passed = all(min(t['full']['absolute']['99375'][0],t['full']['omission'][0],
                     t['assignment']['absolute']['975'][0])>0 for t in primary)
    checks,joint = decisions(primary)
    files = {path.name:b.digest(path) for path in sorted(OUT.glob('*.npz'))}
    record = dict(study=1021,issued=release,lock=pin,assessment=assessment,files=files,panels=panels,
                  passed=passed,component_checks=checks,joint=joint,prior=SCORES)
    print('Scores',m.save(OUT/'scores.json',record),flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
