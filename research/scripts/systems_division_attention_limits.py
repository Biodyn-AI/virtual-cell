"""Post hoc feasibility of stratum-specific mixtures for the Clemson division task."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.optimize import linprog

from scripts import systems_division_attention as m
from scripts import systems_division_attention_score as scoring
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as sampling
from scripts import systems_division_mixture_limits as prior
from scripts.repeat_live_observation import images

SCORES = '3d6bf7bb0c13dc0c044702d43e7db3b50bb78c4d44a8f33155c94f0e625d4100'


def strata(x,f,p):
    hour = x[:,0]
    high = p>=.1
    late = hour>=60
    relative = np.empty(len(f),bool)
    for ix in images(f,hour):
        relative[ix] = p[ix]>=p[ix].mean()
    return dict(fixed=np.zeros(len(f),int),time=late,birth=x[:,2]>0,age=x[:,1]>=12,
                risk=high,relative=relative,time_risk=late.astype(int)*2+high,well=f)


def encode(x):
    return [dict(zip(map(str,np.flatnonzero(row)),row[row>0])) for row in x]


def decode(rows,d):
    x = np.zeros((len(rows),d))
    for j,row in enumerate(rows):
        for i,v in row.items():
            x[j,int(i)] = v
    assert np.all(x>=0) and np.max(np.abs(x.sum(1)-1))<1.e-12
    return x


def solve(errors,f,ids,tests,best):
    # The tangent to squared error at r is 2 r times the new residual, minus r^2.
    size = np.bincount(f)
    d = errors.shape[1]
    groups = int(ids.max())+1
    parts = [np.where(ids==j)[0] for j in range(groups)]
    x = np.full((groups,d),1/d)
    simplex = np.kron(np.eye(groups),np.ones(d))
    upper,lower = np.inf,-np.inf
    planes,states = [],[]
    for iteration in range(120):
        r = np.empty(len(ids))
        for ix,w in zip(parts,x,strict=True):
            r[ix] = errors[ix]@w
        risk = np.bincount(f,weights=r*r)/size
        gap = tests@risk-best
        s = int(gap.argmax())
        if gap[s]<upper:
            upper,proposal = float(gap[s]),encode(x)
        row = 2*r*(tests[s]/size)[f]
        slopes = np.stack([row[ix]@errors[ix] for ix in parts])
        # Allocate the constant equally to the simplexes, so it counts only once.
        planes.append(slopes-(tests[s]@risk+best[s])/groups)
        states.append((s,encode(x)))
        flat = np.array(planes).reshape(len(planes),-1)
        n = flat.shape[1]
        fit = linprog(np.r_[np.zeros(n),1.],A_ub=np.c_[flat*1.e6,-np.ones(len(flat))],
                      b_ub=np.zeros(len(flat)),A_eq=np.c_[simplex,np.zeros(groups)],
                      b_eq=np.ones(groups),bounds=[(0,None)]*n+[(None,None)],method='highs-ds')
        b.require(fit.success,fit.message)
        mix = prior.normalize(-fit.ineqlin.marginals)
        bound = (mix@flat).reshape(groups,d).min(axis=1).sum()
        if bound>lower:
            lower = float(bound)
            dual = [(s,c,z) for c,(s,z) in zip(mix,states,strict=True) if c>0]
        if lower>1.e-10 or upper< -1.e-10 or upper-lower<1.e-10:
            break
        x = np.stack([prior.normalize(row) for row in fit.x[:-1].reshape(groups,d)])
    assert lower<=upper+1.e-12
    return dict(lower=lower,upper=upper,mixture=proposal,planes=dual,iterations=iteration+1)


def confirm(errors,f,ids,tests,best,witness):
    # Re-evaluate each plane in recording order without reusing the fitted matrix.
    x = decode(witness['mixture'],errors.shape[1])
    residual = np.sum(errors*x[ids],axis=1)
    loss = np.array([np.mean(residual[f==j]**2) for j in range(tests.shape[1])])
    upper = np.max(tests@loss-best)
    slopes = np.zeros_like(x)
    constant = weight = 0.
    for s,c,z in witness['planes']:
        assert 0<=s<len(tests) and c>0
        w = decode(z,errors.shape[1])
        weight += c
        constant -= c*best[s]
        for j,t in enumerate(tests[s]):
            rows = f==j
            for k,v in enumerate(w):
                e = errors[rows&(ids==k)]
                r = e@v
                slopes[k] += (2*c*t/rows.sum())*(e.T@r)
                constant -= c*t*(r@r)/rows.sum()
    lower = constant+sum(row.min() for row in slopes)
    discrepancy = max(abs(weight-1),abs(lower-witness['lower']),abs(upper-witness['upper']))
    assert discrepancy<1.e-12,discrepancy
    return loss,discrepancy


def evaluate(scope,site,report,names,bank,lag,f,partitions):
    keep = (lag>=0) if scope=='resolved' else np.ones(len(f),bool)
    units,idx = np.unique(f[keep],return_inverse=True)
    residual = bank[keep]-(lag[keep]>0)[:,None]
    name = site+'_'+scope+'.npz'
    saved = b.load(b.checked(scoring.OUT/name,report['files'][name]))
    np.testing.assert_equal(saved['units'],units)
    assert saved['labels'].tolist()==names[:-1]+[a+'+'+c for j,a in enumerate(names[:-1]) for c in names[j+1:-1]]
    assert len(names)==428 and len(saved['labels'])==91378
    i,j = np.triu_indices(427,1)
    for k in range(len(units)):
        g = residual[idx==k]
        gram = (g.T@g)/len(g)
        single = gram.diagonal()
        np.testing.assert_allclose(single,np.r_[saved['loss'][k,:427],saved['candidate'][k]],atol=2.e-13,rtol=0.)
        np.testing.assert_allclose((single[i]+single[j]+2*gram[i,j])/4,saved['loss'][k,427:],atol=2.e-13,rtol=0.)
    tests = prior.mandatory()
    draw,mass = sampling.draws(6)
    def leaders(matrix):
        return np.concatenate([(matrix[i:i+32]@saved['loss']).min(1) for i in range(0,len(matrix),32)])
    best = leaders(tests)
    reference = leaders(draw)
    tables = {}
    for key,v in partitions.items():
        labels,ids = np.unique(v[keep],return_inverse=True)
        witness = solve(residual,idx,ids,tests,best)
        loss,gap = confirm(residual,idx,ids,tests,best,witness)
        gain = best-tests@loss
        intervals = sampling.limits(reference-draw@loss,mass)
        witness.update(intervals=intervals,point=gain[0],omissions=gain[1:7].tolist(),
                       labels=labels.tolist(),size=np.bincount(ids).tolist(),check=gap)
        tables[key] = witness
        print(scope,key,witness['iterations'],round(1.e6*witness['lower'],3),round(1.e6*witness['upper'],3),
              round(1.e6*intervals['99375'][0],3),flush=True)
    return dict(constraints=tests.tolist(),leaders=best.tolist(),tables=tables)


def run(pin):
    b.require(__debug__,'Use Python checks')
    for rel,value in b.manifest(m.HOME/'limits.sha256',pin).items():
        b.checked(m.HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    site = 'Clemson20'
    report = json.loads(b.checked(scoring.OUT/'scores.json',SCORES).read_text())
    issued = json.loads(b.checked(m.HOME/'issued.json',report['issued']).read_text())
    parent = m.freeze(issued['lock'])
    source = parent,m.parent.freeze(parent['lock'])
    f,h,lag,names,p,_,_ = scoring.history(site,source)
    packet = b.load(b.checked(m.HOME/(site+'.npz'),issued['sites'][site]['file']))
    names += packet['names'].tolist()
    bank = np.column_stack((p,packet['pred']))
    x,fields,pilot,_,key = b.inputs(site)
    np.testing.assert_equal(fields[len(pilot):],f)
    np.testing.assert_equal(x[len(pilot):,0],h)
    np.testing.assert_equal(packet['key'],key)
    partitions = strata(x[len(pilot):],f,bank[:,names.index('phase_anchor')])
    tables = {tag:evaluate(tag,site,report,names,bank,lag,f,partitions) for tag in ('all','resolved')}
    print('Limits',m.save(m.HOME/'limits.json',dict(scores=SCORES,names=names,results=tables,lock=pin)))


if __name__=='__main__':
    run(sys.argv[1])
