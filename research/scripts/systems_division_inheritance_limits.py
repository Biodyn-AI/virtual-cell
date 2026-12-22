"""Optimistic limits on any change confined to available maternal histories."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_division_inheritance as m
from scripts import systems_division_countdown_reach as review
from scripts import systems_division_renewal as b

PLAN = 'c6e2f2476ab7e2f4b0897922fe637d6f2962e793bb516ec1de7bbc07949daf70'


def lower_errors(a,p,y,available,birth):
    original = abs(y-a)
    bank = np.column_stack((a,p))
    best = np.where(y>0,bank.max(1),bank.min(1))
    menu = (y-best)**2
    np.testing.assert_equal(menu,((y[:,None]-bank)**2).min(1))
    assert np.all(~available | birth) and np.all(p[~available]==a[~available,None])
    return dict(complete=(~available)*original**2,birth=(~birth)*original**2,menu=menu,
                sign=np.maximum(0.,original-abs(p[:,-1]-a))**2)


def scale(passes,end):
    if passes(0.):
        return [0.,0.]
    if not passes(end):
        return None
    left,right = 0.,float(end)
    while right-left>1.e-7:
        mid = (right+left)/2
        if mid in (left,right):
            break
        if passes(mid):
            right = mid
        else:
            left = mid
    return [left,right]


def analyze(site,tag,field,lag,a,p,complete,birth,score):
    y = (lag>0).astype(float)
    units,idx = np.unique(field,return_inverse=True)
    name = site+'_'+tag+'.npz'
    packet = b.load(b.checked(m.HOME/'assessment'/name,score['files'][name]))
    np.testing.assert_equal(packet['units'],units)
    mean = review.aggregate(idx)
    w,mass = review.sampling.draws(len(units))
    ref = review.references(packet['loss'],w)
    original = score['panels'][site][tag]
    def compare(error):
        return review.contrast(mean(error),ref,w,mass)
    recorded = compare((y-p[:,-1])**2)
    for k in ('gain','omission'):
        np.testing.assert_allclose(recorded[k],original['comparisons']['full'][k],rtol=0.,atol=1.e-12)
    for k,pair in recorded['absolute'].items():
        np.testing.assert_allclose(pair,original['comparisons']['full']['absolute'][k],rtol=0.,atol=1.e-12)
    np.testing.assert_allclose(mean((a-y)**2),packet['loss'][:,list(packet['labels']).index('paths_anchor')],atol=1.e-12)
    bounds = {k:compare(v) for k,v in lower_errors(a,p,y,complete,birth).items()}
    width = abs(p[:,-1]-a)
    # Once every nonzero displacement can reach the endpoint, larger scales
    # cannot help. Zero movements stay exactly fixed.
    top = 2./float(width[width>0].min()) if np.any(width>0) else 1.
    def passes(amount):
        return compare(np.maximum(0.,abs(a-y)-amount*width)**2)['feasible']
    reach = scale(passes,top)
    assert bounds['sign']['feasible']==passes(1.)
    if reach and reach[1]>0:
        assert not passes(reach[0]) and passes(reach[1])
    counts = {k:[int(mask.sum()),int(y[mask].sum())] for k,mask in
              [('complete',complete),('birth',birth),('movable',width>0)]}
    print(site,tag,counts,reach,[k for k,v in bounds.items() if v['feasible']],flush=True)
    return dict(counts=counts,bounds=bounds,scale=reach,maximum_scale=top)


def run(pin,lock):
    assert __debug__
    for rel,value in b.manifest(m.HOME/'limits.sha256',lock).items():
        b.checked(m.HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    b.checked(Path('docs/systems_division_inheritance_limits_plan.md'),PLAN)
    scores = json.loads(b.checked(m.HOME/'assessment/scores.json',pin).read_text())
    issued = json.loads(b.checked(m.HOME/'issued.json',scores['issued']).read_text())
    parent = json.loads(b.checked(m.parent.HOME/'issued.json',m.PRIOR).read_text())
    assert issued['prior']==m.PRIOR and scores['study']==issued['study']==1030
    panels = {}
    for site,entry in issued['sites'].items():
        sources = json.loads(b.previous('scored.json').read_text())['checks']['history_'+site]['sources']
        [(path,digest)] = [(k,h) for k,h in sources.items() if k.endswith('/later.npz')]
        truth = b.load(b.checked(b.BASE/path,digest))
        lag = truth['lag']
        packet = b.load(b.checked(m.HOME/(site+'.npz'),entry['file']))
        old = b.load(b.checked(m.parent.HOME/(site+'.npz'),parent['sites'][site]['file']))
        for k in ('field','key'):
            np.testing.assert_equal(truth[k],packet[k])
            np.testing.assert_equal(old[k],packet[k])
        a = old['pred'][:,list(old['names']).index('paths_anchor')]
        raw = b.load(b.checked(m.HOME/(site+'_measurements.npz'),entry['measurements']))['raw']
        complete = raw[-len(lag):,0,0,2]>0
        del raw
        assert complete.sum()==entry['available'][1]
        panels[site] = {}
        for tag,use in [('all',slice(None)),('resolved',lag>=0)]:
            panels[site][tag] = analyze(site,tag,truth['field'][use],lag[use],a[use],
                packet['pred'][use],complete[use],packet['birth'][use]>0,scores)
    note = dict(study=1030,uses_answers=True,scores=pin,lock=lock,plan=PLAN,panels=panels)
    print('Saved',m.save(m.HOME/'limits.json',note),flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
