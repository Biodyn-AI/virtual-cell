"""1007 post hoc. Verify coverage of exemptions for the exact six-well interval."""
from pathlib import Path
import json
import sys
import numpy as np
from scripts import systems_division_maturity as m
from scripts import systems_division_maturity_score as scoring
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as sampling
from scripts import systems_division_attention_limits as prior


def budget(mass):
    return int(np.ceil((mass.sum()-1)*.003125))


def performance(loss,tests,target,cost,fixed):
    gain = target-tests@loss
    bounds = sampling.limits(gain[fixed:],cost[fixed:])
    point = float(gain[0] if fixed else np.mean(gain))
    minimum = float(min(gain[1:fixed])) if fixed else point
    return dict(point=point,min_omit=minimum,intervals=bounds,
                failures=int(cost[fixed:][gain[fixed:]<=0].sum()))


def search(errors,f,ids,tests,target,cost,allowed,fixed=0):
    """The support of any positive dual proof supplies a complete branching set."""
    nodes = {}
    calls = 0
    def visit(exempt):
        nonlocal calls
        key = ','.join(map(str,exempt)) or 'root'
        if key in nodes:
            return nodes[key]['status']
        node = nodes[key] = dict(exempt=exempt,status='unknown')
        remaining = allowed-sum(int(cost[s]) for s in exempt)
        assert remaining>=0
        previous = -1
        for threshold in (90,60,30,20,15,6,1):
            if calls>=30:
                break
            active = cost>=threshold
            active[list(exempt)] = False
            if not active.any() or active.sum()==previous:
                continue
            previous = active.sum()
            order = np.flatnonzero(active)
            trial = prior.solve(errors,f,ids,tests[order],target[order])
            calls += 1
            # Reindex tangents into the complete table for independent validation.
            trial['planes'] = [(int(order[i]),a,z) for i,a,z in trial['planes']]
            node['trial'] = trial
            trial['threshold'] = threshold
            loss = measure(errors,f,ids,trial['mixture'])
            trial.update(performance(loss,tests,target,cost,fixed))
            if min(trial['point'],trial['min_omit'],trial['intervals']['99375'][0])>1.e-10:
                node['status'] = 'feasible'
                break
            if trial['lower']>1.e-10:
                support = {s for s,a,z in trial['planes'] if a>0 and cost[s]<=remaining}
                children = [visit(sorted([*exempt,s])) for s in sorted(support)]
                if 'feasible' in children:
                    node['status'] = 'feasible'
                elif all(status=='excluded' for status in children):
                    node['status'] = 'excluded'
                break
        return node['status']
    status = visit([])
    gaps = []
    lower = []
    excluded = set()
    for key,node in sorted(nodes.items(),key=lambda z:-len(z[1]['exempt'])):
        if 'trial' not in node:
            continue
        trial = node['trial']
        keep = np.ones(len(cost),bool)
        keep[node['exempt']] = False
        keep &= cost>=trial['threshold']
        assert all(keep[s] for s,a,z in trial['planes'])
        # confirm() uses all rows for the upper bound. Recompute that bound explicitly.
        loss = measure(errors,f,ids,trial['mixture'])
        full = float(np.max(tests@loss-target))
        assert abs(np.max(tests[keep]@loss-target[keep])-trial['upper'])<1.e-12
        _,gap = prior.confirm(errors,f,ids,tests,target,{**trial,'upper':full})
        gaps.append(float(gap))
        if node['status']=='excluded':
            assert trial['lower']>1.e-10 and gap<1.e-12
            lower.append(trial['lower'])
            # Independently require coverage of every affordable failed tangent.
            removed = set(node['exempt'])
            for i,_,_ in trial['planes']:
                branch = frozenset(removed|{i})
                if cost[list(branch)].sum()<=allowed:
                    assert branch in excluded
            excluded.add(frozenset(removed))
    if status=='excluded':
        assert frozenset() in excluded
    if status=='feasible':
        assert any(min(v['trial']['point'],v['trial']['min_omit'],
                       v['trial']['intervals']['99375'][0])>1.e-10
                   for v in nodes.values() if 'trial' in v)
    return dict(status=status,nodes=nodes,calls=calls,max_discrepancy=max(gaps),
                minimum_certificate=min(lower) if lower else None)


def measure(errors,f,ids,mixture):
    coefficients = prior.decode(mixture,errors.shape[1])
    residual = np.sum(coefficients[ids]*errors,axis=1)
    return np.bincount(f,weights=residual**2)/np.bincount(f)


def evaluate(scope,site,report,names,bank,lag,f,partitions):
    keep = (lag>=0) if scope=='resolved' else np.ones(len(f),bool)
    units,idx = np.unique(f[keep],return_inverse=True)
    residual = bank[keep]-(lag[keep]>0)[:,None]
    name = site+'_'+scope+'.npz'
    saved = b.load(b.checked(scoring.OUT/name,report['files'][name]))
    np.testing.assert_equal(saved['units'],units)
    assert saved['labels'].tolist()==names[:-1]+[a+'+'+c for j,a in enumerate(names[:-1]) for c in names[j+1:-1]]
    assert len(names)==439 and len(saved['labels'])==96141
    i,j = np.triu_indices(438,1)
    for k in range(len(units)):
        g = residual[idx==k]
        gram = (g.T@g)/len(g)
        single = gram.diagonal()
        np.testing.assert_allclose(single,np.r_[saved['loss'][k,:438],saved['candidate'][k]],atol=2.e-13,rtol=0.)
        np.testing.assert_allclose((single[i]+single[j]+2*gram[i,j])/4,saved['loss'][k,438:],atol=2.e-13,rtol=0.)
    draw,mass = sampling.draws(6)
    allowed = budget(mass)
    assert allowed==146
    tests = np.vstack((np.ones(6)/6,(1.-np.eye(6))/5,draw))
    cost = np.r_[np.full(7,allowed+1),mass]
    best = np.concatenate([(tests[i:i+32]@saved['loss']).min(1) for i in range(0,len(tests),32)])
    tables = {}
    for key,v in partitions.items():
        labels,ids = np.unique(v[keep],return_inverse=True)
        proof = search(residual,idx,ids,tests,best,cost,allowed,7)
        proof.update(labels=labels.tolist(),size=np.bincount(ids).tolist())
        tables[key] = proof
        print(scope,key,proof['status'],proof['calls'],proof['minimum_certificate'],flush=True)
    return dict(constraints=tests.tolist(),cost=cost.tolist(),leaders=best.tolist(),tables=tables)


def run(pin):
    SCORES = '4a8c7d3627592bcbfdb80720b6c69f1f41f1974760fe6c9fedcccf575e90f19a'
    b.require(__debug__,'Use Python checks')
    for rel,value in b.manifest(m.HOME/'limits.sha256',pin).items():
        b.checked(m.HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    site = 'Clemson20'
    report = json.loads(b.checked(scoring.OUT/'scores.json',SCORES).read_text())
    issued = json.loads(b.checked(m.HOME/'issued.json',report['issued']).read_text())
    parent = m.freeze(issued['lock'])
    intermediate = m.parent.freeze(parent['lock'])
    source = parent,(intermediate,m.parent.parent.freeze(intermediate['lock']))
    f,h,lag,names,p,_,_ = scoring.history(site,source)
    packet = b.load(b.checked(m.HOME/(site+'.npz'),issued['sites'][site]['file']))
    names += packet['names'].tolist()
    bank = np.column_stack((p,packet['pred']))
    x,fields,pilot,_,key = b.inputs(site)
    np.testing.assert_equal(fields[len(pilot):],f)
    np.testing.assert_equal(x[len(pilot):,0],h)
    np.testing.assert_equal(packet['key'],key)
    partitions = prior.strata(x[len(pilot):],f,bank[:,names.index('phase_anchor')])
    birth = partitions['birth'].astype(int)
    partitions['birth_risk'] = 2*birth+partitions['risk']
    partitions['birth_time_risk'] = 4*birth+partitions['time_risk']
    tables = {tag:evaluate(tag,site,report,names,bank,lag,f,partitions) for tag in ('all','resolved')}
    print('Limits',m.save(m.HOME/'limits.json',dict(scores=SCORES,names=names,results=tables,lock=pin)))


if __name__=='__main__':
    run(sys.argv[1])
