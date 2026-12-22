"""Distinct onset of coordinated and private RNA changes with limiting subunit supply."""
from dataclasses import replace
import numpy as np
from scipy import sparse
from .systems_reliability import WIDTHS
from .systems_translation import bridge

MODES = ("assembly","asm_no_context","asm_scramble_context","asm_coherent_only","asm_unshrunk",
         "asm_sustained","asm_recent","asm_reverse","asm_free","asm_shuffle","asm_geometric",
         "asm_daily","asm_native_rna","asm_668_endpoint","asm_linear","asm_scalar")


def membership(genes,valid,complexes):
    """Deduplicate sets after restricting membership to the observed RNA roster."""
    lookup = {name:i for i,name in enumerate(genes) if valid[i]}
    sets = {tuple(sorted({lookup[g] for g in members if g in lookup}))
            for members in complexes.values()}
    distinct = sorted(c for c in sets if len(c)>1)
    ptr = np.cumsum([0]+[len(c) for c in distinct])
    columns = [i for c in distinct for i in c]
    return sparse.csr_matrix((np.ones(len(columns)),columns,ptr),shape=(len(distinct),len(genes)))


def shuffle(links,known,valid):
    counts = links.getnnz(0)
    perm = np.arange(len(known))
    random = np.random.default_rng(691)
    for count in np.unique(counts[valid]):
        for group in (known,~known):
            rows = valid & group & (counts==count)
            perm[rows] = random.permutation(perm[rows])
    return links[:,perm]


def mixture(z,u,sigma):
    """Twelve-component empirical Bayes posterior for coordinated and private changes."""
    if sigma<=0 or not np.isfinite(sigma) or z.shape!=u.shape or not np.isfinite([z,u]).all():
        raise ValueError("Nonfinite input or invalid group error")
    offsets = np.repeat([0.,1.],len(WIDTHS))
    variance = np.tile(WIDTHS**2,2)
    total = variance+sigma*sigma
    residual = z[:,None]-u[:,None]*offsets
    logp = -.5*(np.log(total)+residual**2/total)
    density = np.exp(logp-logp.max(axis=1,keepdims=True))
    prior = np.full(len(variance),1./len(variance))
    weights = prior
    for step in range(41):
        p = density*weights
        p /= p.sum(axis=1,keepdims=True)
        if step<40:
            weights = (prior+p.sum(axis=0))/(1.+len(z))
    sustained = u*(p@offsets)
    private = (p*residual)@(variance/total)
    return sustained,private,weights


def split(z,u,known,valid,errors):
    a,b = np.zeros_like(z),np.zeros_like(z)
    weights = []
    for group,sigma in zip((known,~known),errors,strict=True):
        use = valid&group
        if not use.any():
            raise ValueError("Empty basal stratum")
        a[use],b[use],fitted = mixture(z[use],u[use],sigma)
        weights.append(fitted.tolist())
    return a,b,weights


def orphans(supply,links,mode="minimum"):
    """Fractional synthesis sent to the provisional pool at each time and gene."""
    if mode=="free" or not links.nnz:
        return np.zeros_like(supply)
    if mode=="geometric":
        # Study 655 uses a row-normalized partner adjacency, not set incidence.
        present = links.getnnz(1)>0
        out = np.zeros_like(supply)
        support = np.exp2((links[present]@np.log2(supply).T).T)
        out[:,present] = .5*np.maximum(0.,supply[:,present]-support)
        return out
    if mode!="minimum":
        raise ValueError("Unknown rule")
    use = links.getnnz(0)
    floor = np.minimum.reduceat(supply[:,links.indices],links.indptr[:-1],axis=1)
    aggregate = (links.T@floor.T).T
    mean = np.divide(aggregate,use,out=supply.copy(),where=use>0)
    return .5*np.maximum(0.,supply-mean)


def integrate(a,b,c,q,links,steps,*,times=(1440,720),mode="minimum"):
    """Use exact survival weights within each midpoint-constant supply interval."""
    if (steps<2 or steps%2 or any(t not in (720,1440) for t in times) or len(times)!=2
            or not np.isfinite([a,b,q,c.rna,c.delay,c.protein]).all()
            or np.min([c.rna,c.delay,c.protein])<=0 or q.min()<0 or q.max()>=1):
        raise ValueError("Invalid history")
    k = np.log(2.)/np.sqrt(c.protein*1440.)
    fast = k+np.log(2.)/120.
    dt = 1440./steps
    enter = -np.expm1(-k*dt)
    short = -np.expm1(-fast*dt)*k/fast
    # Integrate the departure from rest so an unchanged input stays exactly one.
    stock = np.ones_like(a)
    for start in range(0,steps,16):
        t = dt*(np.arange(start,min(start+16,steps))+.5)
        signal = sum(bridge(c,np.maximum(0.,t-(1440.-length)),length)*part
                     for length,part in zip(times,(a,b),strict=True))
        supply = 1./(q+(1.-q)*np.exp2(-np.clip(signal,-6.,6.)))
        provisional = orphans(supply,links,mode)
        if not ((provisional>=0)&(provisional<=supply/2.+1.e-12)).all():
            raise ArithmeticError("Nonconserving provisional flux")
        lag = (1440.-t-.5*dt)[:,None]
        stock += ((supply-1.-provisional)*enter*np.exp(-lag*k)
                  +provisional*short*np.exp(-lag*fast)).sum(0)
    if stock.min()<=0 or not np.isfinite(stock).all():
        raise ArithmeticError("Invalid stock")
    return stock


def forecasts(y,u,known,previous,errors,w,c,native_rna,q,links,partners,wait=lambda:None):
    valid = np.isfinite(y)
    if (not 0<=w<=1 or known.dtype!=bool or not valid.any() or np.isinf(y).any()
            or not np.isfinite([u,previous]).all() or u[~valid].any()):
        raise ValueError("Invalid evidence")
    z = np.where(valid,y-np.nanmedian(y),0.)
    zero = np.zeros_like(z)
    a,b,weights = split(z,u,known,valid,errors)

    def simulate(sustained=a,private=b,clock=c,occupancy=(1.-w)*q,sets=links,steps=256,**opts):
        wait()
        stock = integrate(sustained,private,clock,occupancy,sets,steps,**opts)
        log = np.log2(stock)
        return np.where(valid,(log-np.median(log[valid]))*(1.+w)/2.,0.)

    main = simulate()
    gap = float(np.max(np.abs(main-simulate(steps=512))))
    if not np.isfinite(gap) or gap>=.001:
        raise ArithmeticError("Insufficient midpoint precision")
    shuffled = u.copy()
    rng = np.random.default_rng(691)
    for group in (known,~known):
        rows = valid&group
        shuffled[rows] = rng.permutation(u[rows])
    bank = dict(assembly=main,
                asm_no_context=simulate(*split(z,zero,known,valid,errors)[:2]),
                asm_scramble_context=simulate(*split(z,shuffled,known,valid,errors)[:2]),
                asm_coherent_only=simulate(private=zero),asm_unshrunk=simulate(private=z-a),
                asm_sustained=simulate(times=(1440,1440)),asm_recent=simulate(times=(720,720)),
                asm_reverse=simulate(times=(720,1440)),asm_free=simulate(mode="free"),
                asm_shuffle=simulate(sets=shuffle(links,known,valid)),
                asm_geometric=simulate(sets=partners,mode="geometric"),
                asm_daily=simulate(clock=replace(c,protein=np.full_like(z,1440.))),
                asm_native_rna=simulate(clock=replace(c,rna=native_rna)),
                asm_668_endpoint=simulate(.25*u,previous-.25*u),
                asm_linear=simulate(occupancy=zero),asm_scalar=(.05+.20*w)*(a+b))
    if tuple(bank)!=MODES:
        raise ValueError("Unexpected comparator names")
    info = dict(max_gap=gap,weights=weights,w=w,errors=errors,complexes=links.shape[0],
                members=int(np.count_nonzero(links.getnnz(0))),
                changed_free=int(np.sum(abs(main-bank["asm_free"])>1.e-10)),
                median_sustained=float(np.median(abs(a[valid]))),
                median_private=float(np.median(abs(b[valid]))))
    return bank,info,np.stack([a,b])
