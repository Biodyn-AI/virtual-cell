"""Count-based comparison probabilities for cell-specific protein ranks."""
import numpy as np
from scipy.special import betainc, gammaincc

from scripts.repeat_five_capture import augment_zeros, initial_rates, posterior
from scripts.repeat_percentile_projection import project

METHODS = ('compound_raw','compound_measured','compound_single','compound_poisson',
           'compound_broken','compound_reference','compound_shuffled',
           'measured_fit423','single_fit423','poisson_fit423','broken_fit423',
           'reference_fit423','shuffled_fit423','compound')


def update(x,y,person,rates,mix,fixed):
    """Measured cells come first. Rejected cells are known only on the visible panel."""
    n = len(y)
    observed = np.column_stack((x[:n],y))
    p,s,_ = posterior(observed,rates,mix[person[:n]],fixed)
    mass = np.zeros_like(mix)
    np.add.at(mass,person[:n],p)
    numerator = p.T@observed
    measured = (p*s).sum(0)
    visible = measured.copy()
    if len(x)>n:
        p,s,_ = posterior(x[n:],rates[:,:5],mix[person[n:]],fixed)
        np.add.at(mass,person[n:],p)
        visible += (p*s).sum(0)
        numerator[:,:5] += p.T@x[n:]
    counts = np.bincount(person,minlength=len(mix))
    rejected = augment_zeros(counts,rates[:,:5],mix,fixed)
    visible += rejected.sum(0)*(1. if fixed else 4./(4.+rates[:,:5].sum(1)))
    mass += rejected+1.
    revised = numerator+.01
    revised[:,:5] /= visible[:,None]+.01
    revised[:,5:] /= measured[:,None]+.01
    return revised,mass/mass.sum(1,keepdims=True)


def bin_probability(shape,rate,states,target,edges,fixed):
    """Compute each conditional count CDF once per distinct visible total."""
    if fixed:
        cdf = states@gammaincc(edges+1.,target[:,None])
    else:
        levels,index = np.unique(shape,return_inverse=True)
        prob = rate/(rate+target)
        table = betainc(levels[:,None,None],edges+1.,prob[None,:,None])
        cdf = np.einsum('nk,nkt->nt',states,table[index])
    rows = np.diff(cdf,axis=1,prepend=0.,append=1.)
    if not np.isfinite(rows).all() or rows.min() < -1.e-10:
        raise ArithmeticError('Invalid predictive probability')
    rows = np.maximum(0.,rows)
    return rows/rows.sum(1,keepdims=True)


def midrank(p,other=None):
    """Integrate wins plus half the ties against a draw from the comparison pool."""
    if other is None:
        other = p.mean(0)
    return p@(other.cumsum()-.5*other)


def fit(panels,measured,steps,reference_only,components,fixed):
    n = len(panels)
    x = np.vstack([v[:128] for v in panels]).astype(float)
    y = measured.reshape(-1,6).astype(float)
    rates = initial_rates(np.column_stack((x,y)),components)
    mix = np.full((n,components),1./components)
    person = np.repeat(np.arange(n),128)
    if not reference_only:
        x = np.vstack([x]+[v[128:] for v in panels])
        person = np.r_[person,np.repeat(np.arange(n),[len(v)-128 for v in panels])]
    for _ in range(steps):
        rates,mix = update(x,y,person,rates,mix,fixed)
    return rates,mix


def predict_direct(panels,measured,*,steps=32):
    if (measured.shape!=(len(panels),128,6) or not panels
            or any(v.ndim!=2 or v.shape[1]!=5 or len(v)<=128 for v in panels)
            or any((v<0).any() or (v!=np.floor(v)).any() or not np.isfinite(v).all()
                   for v in [*panels,measured]) or any((v.sum(1)==0).any() for v in panels)):
        raise ValueError('Require positive visible totals and 128 measured count vectors')
    rng = np.random.default_rng(423)
    shuffled = np.stack([rng.permutation(y) for y in measured])
    forecasts = {k:[] for k in METHODS[:7]}
    info = {}
    for j in (0,1,2,3,6):
        fixed = j==3
        rates,mix = fit(panels,shuffled if j==6 else measured,steps,j==1,1 if j==2 else 12,fixed)
        info[METHODS[j]] = dict(min_rate=float(rates.min()),min_mix=float(mix.min()),
                                rates=rates.tolist(),proportions=mix.tolist())
        rate = 4.+rates[:,:5].sum(1)
        for v,y,weights in zip(panels,measured,mix,strict=True):
            query = v[128:].astype(float)
            states,_,_ = posterior(query,rates[:,:5],weights,fixed)
            shape = 4.+query.sum(1)
            ranks = np.empty((len(query),6))
            if j==0:
                reference = np.empty_like(ranks)
                broken = np.empty_like(ranks)
            for m,marker in enumerate(y.T):
                edges = np.unique(np.r_[0,np.sort(marker)[3::4]]).astype(float)
                target = rates[:,5+m]
                p = bin_probability(shape,rate,states,target,edges,fixed)
                ranks[:,m] = midrank(p)
                if j==0:
                    counts = np.bincount(np.searchsorted(edges,marker),minlength=len(edges)+1)
                    reference[:,m] = midrank(p,counts/len(marker))
                    independent = bin_probability(np.full_like(shape,4.),np.full_like(rate,4.),
                                                  states,target,edges,False)
                    broken[:,m] = midrank(independent)
            forecasts[METHODS[j]].append(project(ranks-ranks.mean(0)+.5))
            if j==0:
                forecasts[METHODS[4]].append(project(broken-broken.mean(0)+.5))
                forecasts[METHODS[5]].append(project(reference-reference.mean(0)+.5))
    return forecasts,info


def fits(grams,exclude=None):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown laboratory')
    g = np.mean([m for k,m in grams.items() if k!=exclude],axis=0)
    if g.shape!=(102,102) or not np.isfinite(g).all():
        raise ValueError('Require 101 columns and one target')
    penalty = np.full(101,.0001)
    penalty[np.r_[:54,68:81,91:101]] = .00001
    weights = {}
    for key,extra in zip(METHODS[7:],[95,96,97,98,99,100,94],strict=True):
        ids = np.r_[:94,extra]
        w = np.zeros(101)
        w[ids] = np.linalg.solve(g[np.ix_(ids,ids)]+np.diag(penalty[ids]),g[ids,-1])
        weights[key] = w
    return weights
