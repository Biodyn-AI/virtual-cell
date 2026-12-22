"""1034. Compare with every earlier division method and refit on the same roster."""
import itertools
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_division_growthclock as m
from scripts import systems_division_inheritance_score as prev
from scripts import systems_division_renewal as b
from scripts.systems_division_renewal_score import losses
from scripts.systems_division_duel_score import compare

OUT = m.HOME/'assessment'
COMPONENT = ('refits','paths_anchor','growthclock_departure','growthclock_slow','growthclock_rotate')


def extend(names,before,original):
    assert names[515:]==['inheritance_joint',*m.NAMES[:-1]]
    labels = names+[a+'+'+c for a,c in itertools.combinations(names,2)]
    index = {k:i for i,k in enumerate(labels)}
    assert len(labels)==len(index)==138601
    groups = dict(full=np.arange(len(labels)),singles=np.arange(len(names)))
    prior = np.array([index[key] for key in before])
    for key,cols in original.items():
        if key not in groups and key!='refits':
            groups[key] = prior[cols]
    groups['history1030'] = np.r_[prior,515]
    groups['refits'] = np.array([516,517,index['growthclock_short+growthclock_flat']])
    return labels,groups


def ancestry(parent):
    paths = m.parent.freeze(parent['lock'])
    return parent,(paths,prev.prev.ancestors(paths['lock']))


def parts(field,event,birth,base,own):
    """Split the gain by known birth and target without changing recording weights."""
    code = 2*birth.astype(int)+event.astype(int)
    delta = (base-event)**2-(own-event)**2
    return np.array([np.bincount(code[field==k],weights=delta[field==k],minlength=4)/(field==k).sum()
                     for k in np.unique(field)])


def history(site,source):
    parent,nested = source
    name = site+'.npz'
    packet = b.load(b.checked(m.parent.HOME/name,parent['sites'][site]['file']))
    f,h,lag,names,bank,residual,before = prev.history(site,nested)
    for k in ('field','hour','birth','key'):
        np.testing.assert_equal(packet[k],residual[k])
    np.testing.assert_equal(packet['names'],m.parent.NAMES)
    names += packet['names'].tolist()
    return f,h,lag,names,np.column_stack((bank,packet['pred'])),packet,prev.extend(names[:-1],*before)


def evaluate(site,issued,source,prior):
    packet = b.load(b.checked(m.HOME/(site+'.npz'),issued['sites'][site]['file']))
    field,hour,lag,names,bank,last,before = history(site,source)
    for k in ('field','hour','key','birth'):
        np.testing.assert_equal(packet[k],last[k])
    np.testing.assert_equal(packet['names'],m.NAMES)
    names += list(m.NAMES[:-1])
    labels,groups = extend(names,*before)
    rivals = np.column_stack((bank,packet['pred'][:,:-1]))
    del bank
    own = packet['pred'][:,-1]
    panels = {}
    for mask,use in [('all',np.ones(len(lag),bool)),('resolved',lag>=0)]:
        units = np.unique(field[use])
        y = lag[use]>0
        loss,candidate,chance = losses(field[use],hour[use],y,rivals if mask=='all' else rivals[use],[own[use]])
        name = f'{site}_{mask}.npz'
        saved = b.load(b.checked(prev.OUT/name,prior['files'][name]))
        np.testing.assert_equal(units,saved['units'])
        mapping = groups['history1030']
        np.testing.assert_equal(np.asarray(labels)[mapping[:-1]],saved['labels'])
        gap = max(abs(loss[:,mapping[:-1]]-saved['loss']).max(),abs(loss[:,515]-saved['candidate']).max())
        assert gap<2.e-12
        del saved
        info,omit = compare(names,labels,groups,loss,candidate,chance)
        info.update(n=len(y),events=int(y.sum()),interruptions=int((lag[use]<0).sum()),
                    units=len(units),historical_max_error=gap)
        pieces = parts(field[use],y,packet['birth'][use],rivals[use,names.index('paths_anchor')],own[use])
        assert abs(pieces.mean(0).sum()-info['comparisons']['paths_anchor']['gain'])<1.e-12
        info['birth_event_parts'] = pieces.tolist()
        panels[mask] = info
        with (OUT/name).open('xb') as stream:
            np.savez(stream,labels=labels,loss=loss,candidate=candidate,chance=chance,units=units,
                     omissions=omit,comparisons=list(info['comparisons']))
        print(site,mask,'rank',info['rank'],'gain %',info['comparisons']['full']['pct'],flush=True)
        del loss
    return panels


def run(pin,release,assessment):
    for rel,value in b.manifest(m.HOME/'assessment.sha256',assessment).items():
        b.checked(m.HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    issued = json.loads(b.checked(m.HOME/'issued.json',release).read_text())
    assert issued['lock']==pin and list(issued['sites'])==list(b.SITES)
    parent = m.freeze(pin)
    source = ancestry(parent)
    for site,entry in issued['sites'].items():
        b.checked(m.HOME/f'{site}.npz',entry['file'])
        b.checked(m.HOME/f'{site}_measurements.npz',entry['measurements'])
    prior = json.loads(b.checked(prev.OUT/'scores.json',m.SCORES).read_text())
    assert issued['study']==1034 and issued['prior']==prior['issued']==m.PRIOR
    OUT.mkdir()
    panels = {site:evaluate(site,issued,source,prior) for site in b.SITES}
    primary = [panels[site]['all']['comparisons'] for site in list(b.SITES)[:2]]
    passed = all(min(t['full']['absolute']['99375'][0],t['full']['omission'][0],
                     t['assignment']['absolute']['975'][0])>0 for t in primary)
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in primary)
              for k in ('refits','paths_anchor',*m.NAMES[:-1])}
    files = {path.name:b.digest(path) for path in sorted(OUT.glob('*.npz'))}
    record = dict(study=1034,issued=release,lock=pin,assessment=assessment,files=files,panels=panels,
                  prior=m.SCORES,passed=passed,component_checks=checks,joint=all(checks[k] for k in COMPONENT))
    print('Scores',m.save(OUT/'scores.json',record),flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])

