"""Chromosome-excluded RNA inference and retained versus provisional protein."""
from dataclasses import replace

import numpy as np
from scipy.optimize import nnls

from .systems_translation import bridge

LENGTHS = (360.,720.,1440.)
CONTEXTS = ('regulon','pathway','metabolic','complex')
SIZES = (10,20,50,100,150,250,500,1000)


def contexts(z,chrom,graphs):
    """Use only other chromosomes as donors. Remove whole chromosome totals before projection."""
    _,codes = np.unique(chrom,return_inverse=True)
    mask = np.isfinite(z)
    by_chrom = np.eye(codes.max()+1)[codes]*mask[:,None]
    signal = np.clip(np.where(mask,z,0.),-2.,2.)
    groups = [np.flatnonzero(codes==i) for i in range(by_chrom.shape[1])]
    summaries = np.zeros((len(z),4))
    for j,graph in enumerate(graphs[:3]):
        edges = graph.sign().astype(float)
        sizes = abs(edges)@np.ones(edges.shape[1])
        numer = edges.T@(by_chrom*signal[:,None])
        denom = abs(edges.T)@by_chrom
        means = (numer.sum(1,keepdims=True)-numer)/(1+denom.sum(1,keepdims=True)-denom)
        for k,ids in enumerate(groups):
            summaries[ids,j] = (edges[ids]@means[:,k])/np.maximum(1.,sizes[ids])
    links = graphs[3].tocoo()
    i,j = links.row,links.col
    weights = links.data*(codes[i]!=codes[j])*mask[j]
    valid = np.bincount(i,weights,minlength=len(z))
    total = np.bincount(i,weights*signal[j],minlength=len(z))
    np.divide(total,valid,out=summaries[:,3],where=valid>0)
    return summaries


def ridge(x,y):
    norm = np.sum(x*x,axis=1)
    strength = 10*np.median(norm[norm>0]) if norm.any() else 10.
    root = np.linalg.cholesky(x.T@x+strength*np.eye(x.shape[1]))
    coef,_ = nnls(root.T,np.linalg.solve(root,x.T@y))
    return coef/max(1.,coef.sum())


def fit_contexts(z,chrom,graphs):
    """Nest the exclusion. No other-chromosome feature may contain the query response."""
    modes = {'shared':np.ones(4),'reverse_regulon':np.array([-1.,1.,1.,1.])}
    modes.update({'without_'+name:1.-np.eye(4)[i] for i,name in enumerate(CONTEXTS)})
    shared = {k:np.zeros_like(z) for k in modes}
    for group in np.unique(chrom):
        query = chrom==group
        train = (~query)&np.isfinite(z)
        x = contexts(np.where(train,z,np.nan),chrom,graphs)
        for name,factors in modes.items():
            coef = ridge(x[train]*factors,z[train])
            shared[name][query] = (x[query]*factors)@coef
    return shared


def private(z,known,multiplier):
    """Posterior mean of a noisy residual under an empirically learned scale mixture."""
    out = np.zeros_like(z)
    valid = np.isfinite(z)
    widths = np.array([0.,.05,.15,.45,1.35,4.05])
    for group in (known,~known):
        ids = valid&group
        if not ids.any():
            continue
        train = ids if ids.sum()>=100 else valid
        residual = z[train]
        sigma = max(.03,multiplier*np.median(abs(residual))/.67449)
        spread = widths**2+sigma**2
        def density(values):
            exponents = -.5*((values[:,None]**2)/spread+np.log(spread))
            return np.exp(exponents-exponents.max(1,keepdims=True))
        likelihood = density(residual)
        initial = np.full(len(widths),1/len(widths))
        w = initial
        for _ in range(40):
            prob = likelihood*w
            w = ((prob/prob.sum(1,keepdims=True)).sum(0)+initial)/(len(residual)+1)
        prob = density(z[ids])*w
        out[ids] = z[ids]*((prob/prob.sum(1,keepdims=True))@(widths**2/spread))
    return out


def infer(rna,chrom,graphs,known):
    valid = np.isfinite(rna)
    if (known.dtype!=bool or known.shape!=rna.shape or chrom.shape!=rna.shape
            or np.isinf(rna).any() or not valid.any() or len(np.unique(chrom[valid]))<3):
        raise ValueError('Invalid input RNA')
    z = rna-np.nanmedian(rna)
    projected = fit_contexts(z,chrom,graphs)
    rng = np.random.default_rng(655)
    shared = projected.pop('shared')
    projected['reassigned'] = shared.copy()
    projected['reassigned'][valid] = rng.permutation(shared[valid])
    def combined(mu,mult=.8):
        return mu+private(z-mu,known,mult)
    predictions = dict(centered=z,shared=shared,pointwise=private(z,known,.8),
                       posterior=combined(shared),less_noise=combined(shared,.5),
                       more_noise=combined(shared,1.))
    predictions.update({name:combined(mu) for name,mu in projected.items()})
    return {k:np.where(valid,np.clip(value,-6.,6.),0.) for k,value in predictions.items()}


def compartments(z,c,q,graph,length,steps,extra=np.log(2)/120.,unshrunk=False):
    """Integrate via the exact exponential kernel for a midpoint-constant source.

    Basal stock has no provisional component. A faster loss in the provisional
    compartment is the only way routing changes the observed total stock.
    """
    if (not np.isfinite(z).all() or steps<=0 or length<=0 or extra<0
            or any(np.min(arr)<=0 or not np.isfinite(arr).all() for arr in (c.delay,c.rna,c.protein))
            or not ((q>=0)&(q<1)).all() or graph.shape!=(len(z),len(z))):
        raise ValueError('Invalid kinetics')
    k = np.log(2)/(c.protein if unshrunk else np.sqrt(c.protein*1440.))
    dt = length/steps
    direct = np.exp(-length*k)
    diverted = np.zeros_like(z)
    short = np.zeros_like(z)
    ids = graph.getnnz(1)>0
    links = graph[ids]
    entered = -np.expm1(-dt*k)
    fast = k[ids]+extra
    provisional = -np.expm1(-dt*fast)*k[ids]/fast
    for start in range(0,steps,32):
        steps_in_block = np.arange(start,min(start+32,steps))[:,None]
        remaining = length-dt*(steps_in_block+1)
        times = dt*(steps_in_block[:,0]+.5)
        production = 1./(q+(1.-q)*np.exp2(-bridge(c,times,length)*z))
        rates = entered*np.exp(-remaining*k)
        direct += (rates*production).sum(0)
        if links.nnz:
            peer = np.exp2((links@np.log2(production).T).T)
            excess = .5*np.maximum(0.,production[:,ids]-peer)
            diverted[ids] += (rates[:,ids]*excess).sum(0)
            short[ids] += (provisional*np.exp(-remaining*fast)*excess).sum(0)
    retained = direct-diverted
    return dict(total=retained+short,retained=retained,provisional=short,unrouted=direct)


def predict(z,c,q,graph,steps,**options):
    stocks = [compartments(z,c,q,graph,t,steps,**options)['total'] for t in LENGTHS]
    return np.mean(stocks,axis=0)


def readout(p,valid):
    log = np.log2(p)
    return np.where(valid,.5*(log-np.median(log[valid])),0.)


def candidate(z,valid,c,q,graph,steps,**options):
    return readout(predict(z,c,q,graph,steps,**options),valid)


def renew_bank(rna,inferred,c,native,q,graph,mass,steps):
    valid = np.isfinite(rna)
    z = inferred['posterior']
    pools = [compartments(z,c,q,graph,t,steps) for t in LENGTHS]
    def average(key):
        return np.mean([p[key] for p in pools],axis=0)
    p = average('total')
    main = readout(p,valid)
    bank = dict(renewal=main,renewal_no_routing=readout(average('unrouted'),valid),
                renewal_immediate_loss=readout(average('retained'),valid),
                renewal_early=readout(pools[-1]['total'],valid),
                renewal_late=readout(pools[0]['total'],valid),
                renewal_quarter=main*.5,renewal_full=main*2.,
                renewal_raw=.5*np.log2(p),
                renewal_mass=.5*np.log2(p/np.average(p,weights=mass)))
    for key,v in inferred.items():
        if key!='posterior':
            bank['renewal_'+key] = candidate(v,valid,c,q,graph,steps)
    perm = np.random.default_rng(655).permutation(len(rna))
    shuffled = replace(c,rna=c.rna[perm],delay=c.delay[perm],protein=c.protein[perm])
    uniform = replace(c,delay=np.full_like(z,10.),rna=np.full_like(z,240.),
                      protein=np.full_like(z,1440.))
    bank['renewal_shuffled_complex'] = candidate(z,valid,c,q,graph[perm][:,perm],steps)
    bank['renewal_linear'] = candidate(z,valid,c,0*q,graph,steps)
    bank['renewal_fixed_q'] = candidate(z,valid,c,np.full_like(q,.45),graph,steps)
    bank['renewal_unshrunk'] = candidate(z,valid,c,q,graph,steps,unshrunk=True)
    for name,clock in dict(native=native,uniform=uniform,shuffled=shuffled,
                           no_rna_prior=replace(c,rna=native.rna),
                           no_protein_prior=replace(c,protein=native.protein)).items():
        bank['renewal_'+name] = candidate(z,valid,clock,q,graph,steps)
    bank['zero'] = np.zeros_like(z)
    for name,v in [('raw',rna),('centered',rna-np.nanmedian(rna)),
                   ('shared',inferred['shared']),('posterior',z)]:
        for i in SIZES:
            bank[f'{name}_{i:04d}'] = (i/1000.)*v
    return {k:np.where(valid,v,0.) for k,v in bank.items()}
