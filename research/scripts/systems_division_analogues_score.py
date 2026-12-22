"""1000. Score local fits against the complete historical division field."""
from pathlib import Path
import itertools
import json
import sys
import numpy as np

from scripts import systems_division_analogues as m
from scripts import systems_division_residuals_score as old_score
from scripts import systems_division_environment_score as prior_score
from scripts import systems_division_population_score as previous
from scripts import systems_division_duel_score as earlier
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as old

OUT = m.HOME/'assessment'


def extend(names,before,original):
    assert names[406:]==['residuals_joint',*m.NAMES[:-1]]
    labels = names+[a+'+'+c for a,c in itertools.combinations(names,2)]
    index = {k:i for i,k in enumerate(labels)}
    assert len(labels)==len(index)==86736
    groups = dict(full=np.arange(len(labels)),singles=np.arange(len(names)))
    prior = np.array([index[key] for key in before])
    for key,cols in original.items():
        if key not in groups and key!='refits':
            groups[key] = prior[cols]
    groups['history996'] = np.r_[prior,406]
    groups['refits'] = np.array([407,408,index['analogues_observations+analogues_warnings']])
    return labels,groups


def history(site,source):
    file = site+'.npz'
    residuals,(env,pop) = source
    root = m.parent.parent
    residual = b.load(b.checked(m.parent.HOME/file,residuals['sites'][site]['file']))
    f,h,lag,names,p,inc = previous.prev.inputs(site,json.loads(root.parent.previous('issued.json').read_text()))
    population = b.load(b.checked(root.parent.HOME/file,pop['files'][file]))
    parent = b.load(b.checked(root.HOME/file,env['sites'][site]['file']))
    for k,j in [('field',f),('hour',h),('birth',parent['birth']),('key',parent['key']),('names',m.parent.NAMES)]:
        np.testing.assert_equal(residual[k],j)
    names += ['prevalence_joint',*population['names'].tolist(),*parent['names'].tolist(),*residual['names'].tolist()]
    prior = prior_score.extend(names[:395],*previous.roster(names[:384]))
    before = old_score.extend(names[:406],*prior)
    bank = np.column_stack((p,inc,population['pred'],parent['pred'],residual['pred']))
    return f,h,lag,names,bank,residual,before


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
        mapping = groups['history996']
        np.testing.assert_equal(np.asarray(labels)[mapping[:-1]],saved['labels'])
        gap = max(abs(loss[:,mapping[:-1]]-saved['loss']).max(),abs(loss[:,406]-saved['candidate']).max())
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


CONTRIBUTION = ('residuals_pooled','residuals_early','residuals_late','refits','analogues_reverse','analogues_rotate')


def decisions(primary):
    checks = {k:all(t[k]['absolute']['975'][0]>0 for t in primary) for k in set(CONTRIBUTION)|set(m.NAMES[:-1])}
    return dict(sorted(checks.items())),all(checks[k] for k in CONTRIBUTION)


def run(pin,release,assessment):
    source = m.freeze(pin)
    for rel,value in b.manifest(m.HOME/'assessment.sha256',assessment).items():
        b.checked(m.HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    prior = json.loads(b.checked(old_score.OUT/'scores.json',m.SCORES).read_text())
    issued = json.loads(b.checked(m.HOME/'issued.json',release).read_text())
    assert issued['lock']==pin and list(issued['sites'])==list(b.SITES)
    assert issued['study']==1000 and issued['prior']==prior['issued']==m.PRIOR
    for site,entry in issued['sites'].items():
        b.checked(m.HOME/f'{site}.npz',entry['file'])
    OUT.mkdir()
    panels = {site:evaluate(site,issued,source,prior) for site in b.SITES}
    primary = [panels[site]['all']['comparisons'] for site in list(b.SITES)[:2]]
    passed = all(min(t['full']['absolute']['99375'][0],t['full']['omission'][0],
                     t['assignment']['absolute']['975'][0])>0 for t in primary)
    checks,joint = decisions(primary)
    files = {path.name:b.digest(path) for path in sorted(OUT.glob('*.npz'))}
    record = dict(study=1000,issued=release,lock=pin,assessment=assessment,files=files,panels=panels,
                  passed=passed,component_checks=checks,joint=joint,prior=m.SCORES)
    print('Scores',m.save(OUT/'scores.json',record),flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
