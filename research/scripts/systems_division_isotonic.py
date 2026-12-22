"""989. Limits of monotone recalibration from isotonic fits and feasible lower bounds."""
from collections import Counter
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.optimize import isotonic_regression,linprog
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as sampling
from scripts import systems_division_trajectories as archive
from scripts import systems_division_prevalence as study
from scripts.systems_division_history import save

HOME = b.BASE/'2026-12-19-systems-division-isotonic'
PRIOR = 'c0682db6653522f20b6ba5ff7ff3151e27ad8f841afbd903c2745c599b288080'
PLAN = 'dee2391aa43d62ee5c3db40707f0fa698e0d63dc4456ccc3a0f584b0e638d7d1'
SOURCES = ('duel_joint','duel_rows','pilot_support')


def previous(rel):
    return b.checked(study.HOME/rel,b.manifest(study.HOME/'SHA256SUMS',PRIOR)[rel])


def mandatory():
    w,mass = sampling.draws(6)
    brute = Counter(tuple(np.bincount(v,minlength=6)) for v in itertools.product(range(6),repeat=6))
    assert brute==Counter({tuple(np.rint(s*6).astype(int)):n for s,n in zip(w,mass)})
    assert np.ceil((6**6-1)*.003125)+1==147
    return np.vstack([np.ones(6)/6,(1-np.eye(6))/5,w[mass>=147]])


def solution(y,ranks,idx,coefficients):
    weights = (coefficients/np.bincount(idx))[idx]
    mass = np.bincount(ranks,weights=weights)
    assert np.all(mass>0)
    mean = np.bincount(ranks,weights=weights*y)/mass
    return isotonic_regression(mean,weights=mass).x


def tangent(y,ranks,w,curve):
    """Minimize the first-order lower plane over all monotone vectors in the unit box."""
    residual = curve[ranks]-y
    gradient = 2*np.bincount(ranks,weights=w*residual)
    minimum = min(0.,np.cumsum(gradient[::-1]).min())
    return float(w@(residual**2)-gradient@curve+minimum)


def solve(y,ranks,idx,scenarios,benchmark):
    def shortfall(curve):
        mse = np.bincount(idx,weights=(y-curve[ranks])**2)/counts
        return scenarios@mse-benchmark
    counts = np.bincount(idx)
    assert scenarios.shape==(len(benchmark),len(counts))
    np.testing.assert_allclose(scenarios.sum(1),1.,atol=1.e-14)
    curves,loss = [],[]
    dual = np.ones(len(benchmark))/len(benchmark)
    lo,hi = -np.inf,np.inf
    for step in range(120):
        weights = dual@scenarios
        curve = solution(y,ranks,idx,weights)
        lower = tangent(y,ranks,(weights/counts)[idx],curve)-dual@benchmark
        assert abs(lower-dual@shortfall(curve))<1.e-10
        if lower>lo:
            lo,best_dual = lower,dual.copy()
        curves.append(curve)
        loss.append(shortfall(curve))
        # The LP gives weights on curves and scenarios. Recheck both using the actual
        # squared errors. The loss of an average need not be the average loss.
        n = len(curves)
        fit = linprog(np.r_[np.zeros(n),1.],np.c_[1.e6*np.array(loss).T,-np.ones(len(dual))],
                      np.zeros(len(dual)),np.r_[np.ones(n),0.][None,:],[1.],
                      bounds=[(0,None)]*n+[(None,None)],method='highs')
        assert fit.success
        mix = np.maximum(0.,fit.x[:-1])
        candidate = np.average(curves,axis=0,weights=mix)
        upper = shortfall(candidate).max()
        if upper<hi:
            hi,best_curve = upper,candidate
        assert lo<=hi+1.e-11
        if lo>1.e-10 or hi< -1.e-10 or hi-lo<1.e-10:
            break
        # A tiny uniform component retains every record in the isotonic fit.
        dual = np.maximum(0.,-fit.ineqlin.marginals)+1.e-12
        dual /= dual.sum()
    assert np.all(best_dual>=0) and abs(best_dual.sum()-1)<1.e-11
    assert best_curve.min()>=-1.e-13 and best_curve.max()<=1+1.e-13 and np.diff(best_curve).min(initial=0)>=-1.e-13
    answer = dict(lower=lo,upper=hi,iterations=step+1,scenarios=len(benchmark),
                  decision='impossible' if lo>1.e-10 else ('feasible' if hi< -1.e-10 else 'unresolved'))
    return answer,best_dual,best_curve


def panel(site,mask):
    name = site+'.npz'
    rel = 'assessment/'+name
    path = b.checked(b.HOME/rel,b.manifest(b.HOME/'SHA256SUMS',archive.PRIOR)[rel])
    issued = b.load(study.previous(name))
    with np.load(path) as old:
        for k in ('field','hour'):
            np.testing.assert_equal(old[k],issued[k])
        lag = old['lag']
    take = lag>=0 if mask=='resolved' else np.ones(len(lag),bool)
    units,idx,counts = np.unique(issued['field'][take],return_inverse=True,return_counts=True)
    y = (lag[take]>0).astype(float)
    saved = b.load(previous(f'assessment/{site}_{mask}.npz'))
    np.testing.assert_equal(units,saved['units'])
    table = np.column_stack((saved['loss'],saved['candidate']))
    assert table.shape==(len(counts),69379)
    names = saved['labels'].tolist()+['prevalence_joint']
    scores = {}
    for key in SOURCES:
        prob = issued['base'] if key=='pilot_support' else issued['pred'][:,issued['names'].tolist().index(key)]
        scores[key] = prob[take]
        np.testing.assert_allclose(np.bincount(idx,weights=(scores[key]-y)**2)/counts,
                                   table[:,names.index(key)],atol=2.e-12,rtol=0.)
    return y,idx,scores,table,names


def verify(y,idx,ranks,scenarios,benchmark,w,curve,answer):
    # Recalculate from distinct scenario weights and raw cell residuals.
    counts = np.bincount(idx)
    mass = sum(a*row for a,row in zip(w,scenarios))
    weights = mass[idx]/counts[idx]
    pooled = solution(y,ranks,idx,mass)
    residual = pooled[ranks]-y
    g = np.bincount(ranks,weights=2*residual*weights)
    # A monotone map can only increase at a zero of the cumulative gradient.
    slack = g.cumsum()
    assert abs(slack[-1])<1.e-10 and max(slack)<1.e-10
    assert abs(np.diff(pooled)@slack[:-1])<1.e-10
    lower = sum(residual**2*weights)-sum(w*benchmark)
    mse = np.array([np.mean((y[idx==i]-curve[ranks[idx==i]])**2) for i in range(len(counts))])
    upper = max(sum(row*mse)-bound for row,bound in zip(scenarios,benchmark))
    assert abs(lower-answer['lower'])<1.e-10 and abs(upper-answer['upper'])<1.e-10


def run():
    assert __debug__
    b.checked(Path('docs/systems_division_isotonic_plan.md'),PLAN)
    receipt = json.loads(previous('verification.json').read_text())
    b.checked(previous('assessment/scores.json'),receipt['scores'])
    scenarios = mandatory()
    results = {}
    for mask in ('all','resolved'):
        c,g = [panel(k,mask) for k in ('Clemson20','Granada')]
        assert c[4]==g[4] and c[3].shape[0]==6 and g[3].shape[0]==275
        common = np.zeros((2,281))
        common[0,:6] = 1/6
        common[1,6:] = 1/275
        field = np.vstack((c[3],g[3]))
        cases = dict(clemson=(c[:3],np.ones((1,6))/6,c[3]),
                     granada=(g[:3],np.ones((1,275))/275,g[3]),
                     common=((np.r_[c[0],g[0]],np.r_[c[1],g[1]+6],
                              {k:np.r_[c[2][k],g[2][k]] for k in SOURCES}),common,field),
                     required=(c[:3],scenarios,c[3]))
        records = {}
        for case,((y,idx,bank),weights,errors) in cases.items():
            points = weights@errors
            leaders = points.argmin(1)
            benchmark = points.min(1)
            del points
            curves = dict(weights=weights,leaders=leaders,benchmark=benchmark)
            records[case] = {}
            for key,score in bank.items():
                values,ranks = np.unique(score,return_inverse=True)
                answer,dual,curve = solve(y,ranks,idx,weights,benchmark)
                verify(y,idx,ranks,weights,benchmark,dual,curve,answer)
                print(mask,case,key,answer,flush=True)
                curves.update({key+'_dual':dual,key+'_values':values,key+'_curve':curve})
                records[case][key] = answer
            path = HOME/(mask+'_'+case+'.npz')
            with path.open('xb') as f:
                np.savez(f,**curves)
            records[case]['witness'] = b.digest(path)
            if case!='required':
                records[case].update(best=benchmark.tolist(),winners=[c[4][j] for j in leaders])
        results[mask] = records
    note = dict(study=989,plan=PLAN,prior=PRIOR,panels=results)
    print('Limits',save(HOME/'limits.json',note),flush=True)


if __name__=='__main__':
    run()
