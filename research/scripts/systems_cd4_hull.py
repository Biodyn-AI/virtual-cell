"""905. Bound the observed gain available to a fixed convex blend, with hindsight."""
from pathlib import Path
import gzip
import json
import sys
import numpy as np
from scipy.optimize import minimize,linprog

from scripts.systems_cd4_transfer import inputs,prior,check,SITES

PLAN = '27bc9ad979f750df34e7990cf6d904ab3292c89b656c210772aae6eb130b627b'


def geometry(n,spec,loss):
    """Recover mean residual cross-products from the individual and midpoint scores."""
    q = np.diag(loss[:n])
    for (i,j,a),value in zip(spec,loss,strict=True):
        if a==.5:
            q[i,j] = q[j,i] = 2.*value-.5*(q[i,i]+q[j,j])
    i,j,a = map(np.array,zip(*spec))
    recovered = a*a*q[i,i]+(1.-a)**2*q[j,j]+2.*a*(1.-a)*q[i,j]
    gap = abs(recovered-loss).max()
    check(gap<1.e-12 and np.linalg.eigvalsh(q).min()>-1.e-12,'Inconsistent loss matrix')
    return q,gap


def bounds(q,w,v):
    """For every feasible x, x'Qx ≥ 2 x'Qw − w'Qw for the weighted mean Q."""
    for a in (w,v):
        check(a.min()>=0 and abs(a.sum()-1.)<1.e-12,'Infeasible witness')
    mean = np.einsum('i,ijk->jk',v,q)
    low = max(0.,2.*(mean@w).min()-w@mean@w)
    high = (q@w@w).max()
    check(low<=high+1.e-12 and high-low<2.e-6,'Unresolved gap')
    return low,high


def weights(q):
    """Minimize the largest relative loss, then certify with a separate linear program."""
    m,n,_ = q.shape
    x = np.full(n,1./n)
    start = np.r_[x,(q@x@x).max()]
    linear = np.r_[np.zeros(n),1.]
    def slack(z):
        return z[-1]-q@z[:-1]@z[:-1]
    fit = minimize(lambda z:z[-1],start,jac=lambda z:linear,method='SLSQP',
        constraints=[dict(type='eq',fun=lambda z:z[:-1].sum()-1.,jac=lambda z:1.-linear),
                     dict(type='ineq',fun=slack,jac=lambda z:np.column_stack([-2.*(q@z[:-1]),np.ones(m)]))],
        bounds=[(0.,None)]*(n+1),options=dict(ftol=1.e-13,maxiter=1500))
    w = fit.x[:-1].clip(0.)
    w /= w.sum()
    gradient = 2.*(q@w)-(q@w@w)[:,None]
    cert = linprog(np.r_[np.zeros(m),-1.],A_ub=np.column_stack([-gradient.T,np.ones(n)]),
                   b_ub=np.zeros(n),A_eq=np.r_[np.ones(m),0.][None],b_eq=[1.],
                   bounds=[(0.,None)]*m+[(None,None)],method='highs',
                   options=dict(primal_feasibility_tolerance=1.e-10,dual_feasibility_tolerance=1.e-10))
    check(cert.success,'Supporting plane')
    v = cert.x[:-1].clip(0.)
    return w,v/v.sum()


def run(root,pin):
    check(inputs.sha(inputs.REPO/'docs/systems_cd4_hull_plan.md')==PLAN,'Changed plan')
    path = root.parent/'2026-12-19-systems-cd4-invariant'/'scores'
    with gzip.open(inputs.checked(path/'comparisons.json.gz',pin)) as f:
        last = json.load(f)
    labels,spec = prior.combinations(last['methods'])
    check(last['study']==904 and len(labels)==15251 and labels==last['labels'],'Wrong field')
    panels = []
    for site in SITES:
        loss = np.load(inputs.checked(path/(site+'.npy'),last['files'][site])).mean(0)
        q,gap = geometry(101,spec,loss)
        panels.append((loss,q,gap))
    scenarios,archive = [],[]
    for n in [68,79,101]:
        use = [k for k,(i,j,a) in enumerate(spec) if max(i,j)<n]
        matrix = np.stack([q[:n,:n]/loss[use].min() for loss,q,_ in panels])
        groups = [list(range(6))]
        if n==101:
            groups.extend([[i] for i in range(6)]+[[i,i+1] for i in (0,2,4)])
        for ix in groups:
            w,v = weights(matrix[ix])
            low,high = bounds(matrix[ix],w,v)
            archive.append(dict(w=w.tolist(),v=v.tolist()))
            scenarios.append(dict(n=n,sites=[SITES[i] for i in ix],
                                  low_pct=100.*(1.-high),high_pct=100.*(1.-low)))
            print(n,ix,scenarios[-1]['low_pct'],scenarios[-1]['high_pct'],flush=True)
    stamp = inputs.write(root/'witness.json',archive)
    out = dict(study=905,plan=PLAN,previous=pin,scenarios=scenarios,witness=stamp,
               max_gap=max(r[-1] for r in panels),scope='Observed panel bounds only')
    print(inputs.write(root/'bounds.json',out),flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
