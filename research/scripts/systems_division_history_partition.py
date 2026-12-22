"""Independent check of all secondary rank and magnitude intervals for 922.

The main audit checks the four mean losses and two capture fractions. This
supplement reconstructs the recording contributions and repeats their draws.
"""
import json
import sys
import numpy as np
from scripts import systems_division_history as m
from scripts import systems_division_history_score as scorer
from scripts import systems_division_renewal_verify as ref

if not __debug__:
    raise RuntimeError('Assertions required')


def audit(field,hour,y,ours,rival,summary):
    units,idx,count = np.unique(field,return_inverse=True,return_counts=True)
    total = len(units)
    _,image = np.unique(np.column_stack([field,hour]),axis=0,return_inverse=True)
    groups = np.argsort(image)
    hits = np.zeros((2,total))
    values = np.zeros((4,total))
    for rows in np.split(groups,np.flatnonzero(np.diff(image[groups]))+1):
        site = idx[rows[0]]
        actual = y[rows]
        levels = np.stack([ours[rows],rival[rows]])
        sorted_levels = np.sort(levels)[:,::-1]
        for j in (0,1):
            # For positive cells sum the assigned ranks, averaging each
            # tied block. Squared probability mass is permutation invariant.
            linear = np.zeros(2)
            for i in np.flatnonzero(actual):
                left = np.count_nonzero(levels[j]>levels[j,i])
                right = np.count_nonzero(levels[j]>=levels[j,i])
                hits[j,site] += np.clip((len(rows)/10-left)/(right-left),0.,1.)
                linear += sorted_levels[:,left:right].mean(axis=1)
            values[[j,j+2],site] += actual.sum()+np.sum(levels**2,axis=1)-2*linear
    a,b,c,d = values/count
    order = ((b-a)+(d-c))/2
    distribution = d-a-order
    np.testing.assert_allclose(summary['losses'],(values/count).mean(1),atol=1.e-12,rtol=0.)
    draws = ref.exact_weights(total) if total<=7 else (
        np.random.default_rng(876).multinomial(total,np.full(total,1/total),size=16384)/total)
    metrics = dict(total=d-a,order=order,distribution=distribution,capture=hits[0]-hits[1])
    worst = 0.
    for key,numerator in metrics.items():
        denominator = np.bincount(idx,weights=y) if key=='capture' else np.ones(total)
        archived = summary[key]
        omitted = (np.ones((total,total))-np.eye(total))
        keep = (omitted@denominator)>0
        deleted = (omitted[keep]@numerator)/(omitted[keep]@denominator)
        err = [abs(numerator.sum()/denominator.sum()-archived['gain']),
               abs(deleted.min()-archived['omission'][0]),abs(deleted.max()-archived['omission'][1])]
        norm = draws@denominator
        assert np.count_nonzero(norm<=0)==archived['undefined']
        if np.any(norm<=0):
            assert archived['bounds'] is None
        else:
            for level,pair in ref.intervals((draws@numerator)/norm).items():
                err.append(float(np.max(abs(pair-archived['bounds'][level]))))
        worst = max(worst,*err)
    assert worst<1.e-11
    return float(worst)


def run(pin):
    doc = json.loads(ref.pinned(scorer.OUT/'scores.json',pin).read_text())
    released = json.loads(ref.pinned(m.HOME/'issued.json',doc['issued']).read_text())
    m.freeze(doc['lock'])
    errors = {}
    for site,panels in doc['panels'].items():
        f,h,lag,names,p,ours,_ = scorer.source(site,released)
        for mask,info in panels.items():
            label = info['comparisons']['history907']['winner']
            rows = lag>=0 if mask=='resolved' else np.ones(len(lag),bool)
            prior = np.mean([p[rows,names.index(name)] for name in label.split('+')],axis=0)
            errors[site+'_'+mask] = audit(f[rows],h[rows],lag[rows]>0,ours[rows],prior,
                                          info['review']['partition'])
        del p
    receipt = dict(study=922,scores=pin,errors=errors)
    print(errors)
    print('Checked',m.save(m.HOME/'partition_check.json',receipt))


if __name__=='__main__':
    run(sys.argv[1])
