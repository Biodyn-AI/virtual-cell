"""Audit 1054 using a supporting line and literal six-recording bootstrap draws."""
from collections import Counter
import hashlib
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.optimize import isotonic_regression
from scripts import division1054 as d
from scripts import systems_division_renewal as b

PIN = '7071f6f2c5a41c94e29e804f3f0ee8d91b45267b536ae2de8032642827def4ba'


def lower(p,y,w,f):
    """Lower bound the weighted error of any nondecreasing probability map."""
    loss = w@((f-y)**2)
    _,inv = np.unique(p,return_inverse=True)
    slope = 2*w*(f-y)
    gradient = np.bincount(inv,weights=slope)
    # Every monotone [0,1] map is a mixture of suffix indicators and zero.
    smallest = min(0.,np.cumsum(gradient[::-1]).min())
    return float(loss),float(loss-slope@f+smallest)


def verify():
    report = json.loads(b.checked(Path('results/division1054.json'),PIN).read_bytes())
    proof = report['calibration']['monotone_mandatory']['certificate']
    saved = json.loads(b.checked(Path('results/division1049_scores.json'),d.SCORES).read_bytes())
    issued = json.loads(b.checked(Path('results/division1049_issued.json'),d.ISSUE).read_bytes())
    p,y,record,losses = [],[],[],[]
    for site in ('Clemson20','Granada'):
        packet = b.load(b.checked(d.scoring.m.HOME/(site+'.npz'),issued['sites'][site]['file']))
        file = site+'_all.npz'
        scores = b.load(b.checked(d.scoring.OUT/file,saved['files'][file]))
        fields,ids = np.unique(packet['field'],return_inverse=True)
        np.testing.assert_equal(fields,scores['units'])
        p.append(packet['pred'][:,-1])
        y.append((d.scoring.outcomes(site,packet)>0).astype(float))
        record.append(ids)
        losses.append(scores['candidate'])
        if site=='Clemson20':
            with np.load(d.scoring.PREV/'assessment'/file) as source:
                old = source['loss']
                np.testing.assert_equal(fields,source['units'])
            assert hashlib.sha256(old.tobytes()).hexdigest()==report['clemson_member_sha256']
            rivals = np.column_stack((old,scores['extras']))
            assert rivals.shape==(6,150574)
    # Enumerate ordered draws independently. Select all frequencies capable of
    # occupying both endpoints at the lower 0.3125th percentile.
    counts = Counter(tuple(sorted(row)) for row in product(range(6),repeat=6))
    label,mass = zip(*sorted(counts.items()))
    w = np.array([np.bincount(row,minlength=6) for row in label])/6
    mandatory = np.flatnonzero(np.array(mass)>np.ceil(.003125*(6**6-1)))
    assert len(mandatory)==report['mandatory_compositions']
    best = np.concatenate([(group@rivals).min(1) for group in np.array_split(w,25)])
    cost = np.bincount(record[0],weights=(1.-p[0])**2*y[0])/np.bincount(record[0])
    no_false = np.quantile(np.repeat(best-w@cost,mass),.003125)
    assert no_false<0
    # Recover the specific point, omission or compulsory draw used by each
    # nonnegative dual weight. No optimizer or active-set search is required.
    strata = np.zeros(281)
    evidence = []
    for index,weight in zip(proof['indices'],proof['weights'],strict=True):
        assert weight>=0
        if index<2:
            site = ('Clemson20','Granada')[index]
            weights = np.full(len(losses[index]),1./len(losses[index]))
            base = saved['panels'][site]['all']['comparisons']['full']['brier']
            region = slice(0,6) if index==0 else slice(6,None)
            title = site+' point'
        elif 8<=index<283:
            omitted = index-8
            weights = np.ones(275)/274
            weights[omitted] = 0.
            column = scores['comparisons'].tolist().index('full')
            base = weights@losses[1]+scores['omissions'][omitted,column]
            region = slice(6,None)
            title = 'Granada omit '+str(omitted+1)
        else:
            assert index>=283
            j = mandatory[index-283]
            weights,base = w[j],best[j]
            region = slice(0,6)
            title = 'Clemson20 counts '+str((6*weights).astype(int).tolist())+' frequency '+str(mass[j])
        strata[region] += weight*weights/base
        evidence.append(dict(criterion=title,weight=weight,reference=base))
    assert abs(sum(proof['weights'])-1.)<1.e-12
    ids = np.r_[record[0],6+record[1]]
    p,y = np.concatenate(p),np.concatenate(y)
    weights = (strata/np.bincount(ids))[ids]
    _,inv = np.unique(p,return_inverse=True)
    total = np.bincount(inv,weights=weights)
    mean = np.bincount(inv,weights=weights*y)/total
    proposal = isotonic_regression(mean,weights=total).x[inv]
    value,bound = lower(p,y,weights,proposal)
    assert 100*(1-bound)<-.07
    print(json.dumps(dict(diagnostic=PIN,weighted_loss=value,tangent_lower=bound,
                          upper_pct=100*(1-bound),zero_false_lower=no_false,
                          support=evidence),allow_nan=False))


if __name__=='__main__':
    verify()
