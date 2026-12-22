"""Learn common mixture weights from earlier studies using their prediction errors."""
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from scripts.repeat_convex_audit import reconstruct, optimum
from scripts.repeat_surface_score import envelope


TASKS = {213:('sparse',20),214:('pooled',29),215:('reliability',25)}
ALPHA = .05/(216*217)


def fit(groups):
    """Minimize the largest loss ratio relative to each site's own optimum."""
    gram = np.stack(list(groups.values()))
    mean = optimum(gram.mean(0))[0]
    best = np.asarray([optimum(g)[2] for g in gram])
    if not (best>1.e-9).all():
        raise ValueError('Ratio requires a positive reference error')
    relative = gram/best[:,None,None]

    def risk(w):
        return np.einsum('i,kij,j->k',w,relative,w)

    def evaluate(proportions):
        # For any distribution of sites its average optimum is a lower bound
        # on the worst-site loss. Its optimizer gives a feasible upper bound.
        combined = np.einsum('k,kij->ij',proportions,relative)
        return optimum(combined)

    def objective(proportions):
        w,_,value = evaluate(proportions)
        return -value,-risk(w)

    p = np.ones(len(groups))/len(groups)
    if len(p)>1:
        solve = minimize(objective,p,method='SLSQP',jac=True,bounds=[(0.,1.)]*len(p),
                         constraints=dict(type='eq',fun=lambda x:x.sum()-1,jac=lambda x:np.ones_like(x)),
                         options=dict(ftol=1.e-14,maxiter=300))
        p = solve.x.clip(0,1)
        p /= p.sum()
    w,lower,_ = evaluate(p)
    upper = float(risk(w).max())
    if not -1.e-10<=upper-lower<1.e-7:
        raise ArithmeticError(f'Unresolved minimax bounds {lower} to {upper}')
    return dict(sites=list(groups),mean=mean.tolist(),minimax=w.tolist(),
                lower=lower,upper=upper,adversary=p.tolist(),mean_regret=risk(mean).tolist(),
                minimax_regret=risk(w).tolist())


def costs(grams,model):
    weights = np.array([model['mean'],model['minimax']])
    if (weights.shape!=(2,grams.shape[-1]) or not np.isfinite(weights).all() or
            weights.min()<0 or np.max(abs(weights.sum(1)-1))>1.e-12):
        raise ValueError('Expected two simplex weight vectors')
    return np.einsum('ki,...ij,kj->...k',weights,grams,weights)


def assessment(scores,methods,additional,draws,*,held=False):
    """Use the original nominee last. Never confuse the first mixture with that column."""
    def compare(matrix,names):
        return envelope(matrix,names,len(names)-1,draws=draws,seed=216,
                        alpha=ALPHA,two_sites=True,detailed=False)
    output = {}
    for j,key in enumerate(('mean','minimax')):
        output['prior_vs_'+key] = compare(np.c_[additional[:,j],scores[:,-1]],[key,methods[-1]])
        output[key+'_vs_registered'] = compare(np.c_[scores,additional[:,j]],methods+[key])
    if held:
        combined = np.c_[scores[:,:-1],additional,scores[:,-1]]
        output['prior_vs_expanded'] = compare(combined,methods[:-1]+['mean','minimax',methods[-1]])
    return output


def development(records,prior,count,draws=16384):
    names = next(iter(records.values()))['methods'][:count]
    if prior in names or any('+' in k for k in names):
        raise ValueError('Invalid predictor labels')
    groups = {}
    for site,row in records.items():
        labels = row['methods']
        if labels[:count]!=names or labels[-1]!=prior:
            raise ValueError('Inconsistent method order')
        groups[site] = reconstruct(np.array(row['scores']),labels,names)
    means = {k:g.mean(0) for k,g in groups.items()}
    models,comparisons = {},{}
    for site,row in records.items():
        models[site] = fit({k:v for k,v in means.items() if k!=site})
        comparisons[site] = assessment(np.array(row['scores']),row['methods'],costs(groups[site],models[site]),draws)
    return dict(names=names,deploy=fit(means),omitted=models,comparisons=comparisons)


def train(folder):
    fits = {}
    for protocol,(label,count) in TASKS.items():
        path = folder/f'repeat_{label}_transfer.json.gz'
        suffix = '_development' if protocol in (213,214) else ''
        record = json.loads((folder/f'repeat_{label}{suffix}_recovery.json').read_bytes())
        h = sha256(path.read_bytes()).hexdigest()
        if record['outputs_sha256']['results/'+path.name]!=h:
            raise ValueError('Different development scores')
        with gzip.open(path) as raw:
            report = json.load(raw)
        fits[protocol] = dict(source=h,**development(report,label,count))
    return fits


if __name__=='__main__':
    folder = Path('results')
    out = folder/'repeat_minimax_fit.json'
    raw = json.dumps(train(folder),allow_nan=False,indent=2)+'\n'
    if not out.exists():
        out.write_text(raw)
    if out.read_text()!=raw:
        raise ValueError('Different existing combination weights')
