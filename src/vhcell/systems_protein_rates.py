"""One-day protein renewal followed by an equal-mass, mixed-reporter readout."""
from dataclasses import replace
from itertools import permutations

import numpy as np
from scipy import sparse
from scipy.integrate import quad_vec
from scipy.special import exprel, roots_legendre

from .systems_translation import bridge

LENGTHS = (360.,720.,1440.)


def partners(genes,available,complexes):
    """Sum inverse partner counts across complexes, retaining only eligible RNA."""
    ids = {g:i for i,g in enumerate(genes) if available[i]}
    links = []
    for symbols in complexes.values():
        members = sorted({ids[g] for g in symbols if g in ids})
        if len(members)>1:
            w = 1./(len(members)-1)
            links.extend((i,j,w) for i,j in permutations(members,2))
    n = len(genes)
    if not links:
        return sparse.csr_matrix((n,n))
    left,right,weights = zip(*links,strict=True)
    matrix = sparse.csr_matrix((weights,(left,right)),shape=(n,n))
    total = np.asarray(matrix.sum(1)).ravel()
    return matrix.multiply(1./np.where(total>0.,total,1.)[:,None]).tocsr()


def shuffle(strata,eligible):
    rng = np.random.default_rng(639)
    index = np.arange(len(eligible))
    for value in np.unique(strata[eligible]):
        ids = np.flatnonzero(eligible&(strata==value))
        index[ids] = rng.permutation(ids)
    return index


def shuffle_graph(graph,modeled):
    degree = graph.getnnz(1)
    ids = shuffle(2*degree+modeled,degree>0)
    return graph[ids][:,ids]


def renew(z,c,q,length,order=128,*,unshrunk=False,graph=None):
    """Convolve the saturating synthesis ratio with exponential protein survival."""
    nodes,weights = roots_legendre(order)
    elapsed = (length/2.)*(1+nodes)
    m = np.exp2(bridge(c,elapsed,length)*z)
    production = m/(1.-q+q*m)
    k = np.log(2.)/(c.protein if unshrunk else np.sqrt(c.protein*1440.))
    kernel = (length/2.)*weights[:,None]*k*np.exp((elapsed-length)[:,None]*k)
    stock = np.exp(-length*k)+(production*kernel).sum(axis=0)
    if graph is not None and graph.nnz:
        # The limiting subunit may switch abruptly, so resolve this term with
        # composite quadrature and more panels near the rapid initial rise.
        ids = graph.getnnz(1)>0
        neighborhood = graph[ids][:,ids]
        timing = replace(c,rna=c.rna[ids],delay=c.delay[ids])
        intervals = length*(np.arange(49)/48.)**2
        loss = np.zeros(ids.sum())
        for start,end in zip(intervals[:-1],intervals[1:],strict=True):
            ds = (end-start)/2.
            t = start+ds*(1.+nodes)
            u = 1./(q[ids]+(1.-q[ids])*np.exp2(-z[ids]*bridge(timing,t,length)))
            peer = np.exp2((neighborhood@np.log2(u).T).T)
            excess = .5*np.maximum(0.,u-peer)
            loss += ds*(weights@(excess*np.exp((t-length)[:,None]*k[ids])))*k[ids]
        stock[ids] -= loss
    return stock


def observe(p,mass,fraction):
    """Normalize on a linear mass scale before adding a neutral background."""
    scale = np.average(p,weights=mass)
    return np.log2(1.-fraction+fraction*p/scale)


def adaptive(z,c,q,mass):
    """Independent adaptive integral of the main stock with stable equal-rate limit."""
    low = np.minimum(1/c.delay,np.log(2.)/c.rna)
    span = abs(1/c.delay-np.log(2.)/c.rna)
    k = np.log(2.)/np.sqrt(1440.*c.protein)
    def step(t):
        return 1.-np.exp(-low*t)*(1.+low*t*exprel(-span*t))
    stocks=[]
    for length in LENGTHS:
        endpoint=step(length)
        def integrand(t):
            ratio = 1./(q+(1.-q)*np.exp2(-z*step(t)/endpoint))
            return k*np.exp(-k*(length-t))*(ratio-1.)
        change,error = quad_vec(integrand,0.,length,epsabs=1.e-11,epsrel=1.e-11,norm='max')
        if not np.isfinite(error) or error>1.e-8:
            raise ArithmeticError('Adaptive integral failed')
        stocks.append(1.+change)
    p = sum(stocks)/3.
    return np.log1p(.5*(p/(mass@p/mass.sum())-1.))/np.log(2.)


def alternatives(rna,c,masks,q,mass,copies,graph,order=128):
    valid = np.isfinite(rna)
    modeled = masks['modeled']
    if (not np.array_equal(valid,masks['finite_rna']) or not valid.any() or np.isinf(rna).any()
            or np.any((q<0)|(q>1)) or graph.shape!=(len(q),len(q))):
        raise ValueError('Misaligned or invalid forecast input')
    for v in (c.delay,c.rna,c.protein,q,mass,copies,c.demand):
        if v.shape!=rna.shape or not np.isfinite(v).all() or np.min(v)<0 or not v.any():
            raise ValueError('Invalid rates or mass support')
    if min(np.min(v) for v in (c.delay,c.rna,c.protein))<=0:
        raise ValueError('Require positive time constants')
    z = np.where(valid,rna,0.)
    stocks = [renew(z,c,q,length,order) for length in LENGTHS]
    p = np.mean(stocks,axis=0)
    primary = observe(p,mass,.5)
    raw = np.log2(p)
    median = raw-np.median(raw[valid])
    scale = np.average(p,weights=mass)
    def constant(value):
        return np.full_like(z,value)
    values = dict(stock=raw,median=median,median_compressed=np.log2(.5+.5*np.exp2(median)),
                  absolute=np.log2(.5+.5*p),loaded=observe(p,mass,1.),low=observe(p,mass,.25),
                  high=observe(p,mass,.75),offset=constant(np.log2(.5+.5/scale)),
                  offset_raw=constant(-np.log2(scale)),mean_only=constant(np.median(primary[valid])))
    strata=2*modeled+valid
    shuffled_mass = mass[shuffle(strata,mass>0)]
    weights = dict(equal_mass=np.ones_like(z),copies=copies,demand=c.demand,
                   restricted_mass=mass*(c.demand>0),shuffle_mass=shuffled_mass)
    for name,w in weights.items():
        values[name]=observe(p,w,.5)

    def alternative(clock=c,occupancy=q,**kwargs):
        stock = np.mean([renew(z,clock,occupancy,length,order,**kwargs) for length in LENGTHS],axis=0)
        return observe(stock,mass,.5)
    fixed_q = constant(.45)
    neutral_rna = replace(c,rna=constant(240.),delay=constant(10.))
    code = 8*strata+4*masks['span_known']+2*masks['rna_measured']+masks['protein_measured']
    ids = shuffle(code,np.ones(len(z),bool))
    rotated = replace(c,delay=c.delay[ids],rna=c.rna[ids],protein=c.protein[ids])
    values.update(uniform_protein=alternative(replace(c,protein=constant(1440.))),
                  unshrunk=alternative(unshrunk=True),uniform_rna=alternative(neutral_rna),
                  uniform=alternative(replace(neutral_rna,protein=constant(1440.)),fixed_q),
                  shuffle_clocks=alternative(rotated),fixed_q=alternative(occupancy=fixed_q),
                  shuffle_q=alternative(occupancy=q[shuffle(strata,masks['occupancy'])]),
                  linear=alternative(occupancy=constant(0.)),
                  early=observe(stocks[-1],mass,.5),late=observe(stocks[0],mass,.5),
                  complex=alternative(graph=graph),
                  complex_shuffle=alternative(graph=shuffle_graph(graph,modeled)))
    rna_normalizer = np.log2(np.average(np.exp2(z),weights=mass))
    for size in (10,20,50,100,250,500,1000):
        slope=size/1000.
        values[f'rna_mass_{size:04d}'] = slope*(z-rna_normalizer)
        values[f'mass_rna_{size:04d}'] = slope*z-np.log2(np.average(np.exp2(slope*z),weights=mass))
        values[f'rna_offset_{size:04d}'] = constant(-slope*rna_normalizer)
    for size in (10,20,40,80,160):
        values[f'constant_minus_{size:04d}'] = constant(-size/1000.)
        values[f'constant_plus_{size:04d}'] = constant(size/1000.)
    if any(not v.shape==z.shape or not np.isfinite(v).all() for v in [*values.values(),primary]):
        raise ArithmeticError('Incomplete prediction')
    bank = {'rates_'+k:np.where(valid,v,0.) for k,v in values.items()}
    bank['rates'] = np.where(valid,primary,0.)
    return bank
