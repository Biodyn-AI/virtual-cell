"""980. Certify necessary conditions for fixed mixtures of issued forecasts."""
from collections import Counter
import itertools
import json
import numpy as np
from scipy.optimize import linprog
from scripts import systems_division_memory_assess as scores
from scripts import systems_division_memory_score as predictions
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as sampling
from scripts.systems_division_history import save

HOME = b.BASE/'2026-12-19-systems-division-mixture-limits'
ISSUE = 'e74e1a2ad84f2059bf6623ae3e88f856ed331b4fc5711d23c9641b43ff2e7b68'
ASSESSMENT = '24c8011765b7de6d807c74b6bdad17335d78296b96ee4dc33c6191c9bc6d2b03'


def mandatory():
    weights,mass = sampling.draws(6)
    return np.vstack([np.ones(6)/6,(1-np.eye(6))/5,weights[mass>=147]])


def normalize(v):
    clipped = np.maximum(0.,v)
    assert np.isfinite(clipped).all() and clipped.sum()>0
    return clipped/clipped.sum()


def solve(gram,weights,best):
    """Use the LP only to propose feasible witnesses. Report bounds from the witnesses."""
    dimension = gram.shape[-1]
    planes,states,scenarios = [],[],[]
    x = np.full(dimension,1./dimension)
    lower,upper = -np.inf,np.inf
    for step in range(160):
        gradients = gram@x
        losses = gradients@x
        excess = weights@losses-best
        scenario = int(np.argmax(excess))
        if excess[scenario]<upper:
            upper,point = float(excess[scenario]),x.copy()
        slopes = 2*weights[scenario]@gradients
        planes.append(slopes-weights[scenario]@losses-best[scenario])
        states.append(x)
        scenarios.append(scenario)
        # Work in millionths so that solver tolerances stay small on the Brier scale.
        table = np.stack(planes)
        program = linprog(np.r_[np.zeros(dimension),1.],A_ub=np.c_[1.e6*table,-np.ones(len(table))],
                          b_ub=np.zeros(len(table)),A_eq=np.r_[np.ones(dimension),0.][None,:],b_eq=[1.],
                          bounds=[(0,None)]*dimension+[(None,None)],method='highs-ds')
        b.require(program.success,program.message)
        mix = normalize(-program.ineqlin.marginals)
        bound = float((mix@table).min())
        if bound>lower:
            lower = bound
            dual = [(s,float(p),w.tolist()) for s,p,w in zip(scenarios,mix,states,strict=True) if p>0]
        if lower>1.e-10 or upper< -1.e-10 or upper-lower<1.e-10:
            break
        x = normalize(program.x[:-1])
    assert lower<=upper+1.e-12
    return dict(lower=lower,upper=upper,mixture=point.tolist(),planes=dual,iterations=step+1)


def direct_check(errors,tests,best,witness):
    """Evaluate every active tangent by differentiating observation losses directly."""
    def vertices(x,s):
        out = np.zeros(len(x))
        for weight,group in zip(tests[s],errors,strict=True):
            if weight:
                residual = group@x
                out += weight*(2*(residual@group)-residual@residual)/len(group)
        return out-best[s]
    mix = np.array(witness['mixture'])
    assert mix.min()>=0 and abs(mix.sum()-1)<1.e-12
    losses = np.asarray([np.mean((g@mix)**2) for g in errors])
    upper = float(max(tests@losses-best))
    plane = np.zeros(len(mix))
    total = 0.
    for s,p,x in witness['planes']:
        assert 0<=s<len(tests) and p>0 and min(x)>=0 and abs(sum(x)-1)<1.e-12
        total += p
        plane += p*vertices(np.array(x),s)
    assert abs(total-1.)<1.e-12
    discrepancy = max(abs(float(plane.min())-witness['lower']),abs(upper-witness['upper']))
    assert discrepancy<1.e-12
    return discrepancy


def panel(site,scope,packet,summary):
    f,_,lag,names,p,own,_ = packet
    use = np.ones(len(f),bool) if scope=='all' else lag>=0
    fields = np.unique(f[use])
    errors = []
    for value in fields:
        take = use&(f==value)
        errors.append(np.column_stack([p[take],own[take]])-(lag[take]>0)[:,None])
    file = f'{site}_{scope}.npz'
    path = b.checked(scores.OUT/file,summary['files'][file])
    with np.load(path) as saved:
        np.testing.assert_equal(fields,saved['units'])
        labels = saved['labels'].tolist()
        assert labels==names+[a+'+'+c for a,c in itertools.combinations(names,2)]
        loss = saved['loss']
        candidate = saved['candidate']
    n = len(names)
    assert n==337 and len(labels)==56953
    left,right = np.triu_indices(n,1)
    # Aggregate Granada once. Its only required constraint here is the point estimate.
    grams = []
    for j,g in enumerate(errors):
        gram = g.T@g/len(g)
        np.testing.assert_allclose(np.diag(gram),np.r_[loss[j,:n],candidate[j]],rtol=0.,atol=2.e-13)
        pairs = 2*loss[j,n:]-.5*(loss[j,left]+loss[j,right])
        np.testing.assert_allclose(gram[left,right],pairs,rtol=0.,atol=2.e-13)
        if site=='Granada' and grams:
            grams[0] += gram
        else:
            grams.append(gram)
    if site=='Granada':
        grams[0] /= len(errors)
    return np.stack(grams),loss,errors,names+['memory_joint']


def run():
    assert __debug__
    receipt = json.loads(b.checked(predictions.HOME/'issued.json',ISSUE).read_bytes())
    summary = json.loads(b.checked(scores.OUT/'scores.json',ASSESSMENT).read_bytes())
    assert summary['issued']==ISSUE and summary['study']==receipt['study']==978
    predictions.freeze(receipt['lock'])
    tests = mandatory()
    brute = Counter(tuple(np.bincount(v,minlength=6)) for v in itertools.product(range(6),repeat=6))
    assert {tuple(row) for row in np.rint(6*tests[7:]).astype(int)}=={k for k,v in brute.items() if v>=147}
    assert len(tests)==128
    source = [scores.source(site,receipt) for site in ('Clemson20','Granada')]
    answers = dict(study=980,assessment=ASSESSMENT,weights=tests.tolist(),results={})
    for scope in ('all','resolved'):
        c,l1,first,names = panel('Clemson20',scope,source[0],summary)
        g,l2,second,other = panel('Granada',scope,source[1],summary)
        assert names==other
        answers['names'] = names
        thresholds = (tests@l1).min(1)
        bootstrap = solve(c,tests,thresholds)
        bootstrap['discrepancy'] = direct_check(first,tests,thresholds,bootstrap)
        point = np.array([l1.mean(0).min(),l2.mean(0).min()])
        common = solve(np.stack([c.mean(0),g[0]]),np.eye(2),point)
        raw_weights = np.zeros((2,len(first)+len(second)))
        raw_weights[0,:len(first)] = 1/len(first)
        raw_weights[1,len(first):] = 1/len(second)
        common['discrepancy'] = direct_check(first+second,raw_weights,point,common)
        answers['results'][scope] = dict(common=common,bootstrap=bootstrap,point=point.tolist(),
                                        thresholds=thresholds.tolist())
        for test,fit in [('common',common),('bootstrap',bootstrap)]:
            print(scope,test,fit['lower'],fit['upper'],fit['iterations'],fit['discrepancy'],flush=True)
        del first,second
    print('Verified',save(HOME/'limits.json',answers))


if __name__=='__main__':
    run()
