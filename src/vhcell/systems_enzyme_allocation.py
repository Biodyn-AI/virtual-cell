"""Translate Boolean enzyme rules to a common inventory of candidate assemblies."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy import sparse
from .systems_metabolic import rule_genes


def alternatives(rule):
    """Minimal sufficient sets implement idempotence and Boolean absorption."""
    if isinstance(rule,str):
        return {frozenset([rule])}
    op,children = rule
    sets = [alternatives(c) for c in children]
    if op=='and':
        raw = {frozenset.union(*t) for t in product(*sets)}
    elif op=='or':
        raw = set.union(*sets)
    else:
        raise ValueError('Unknown gene-rule operation')
    return {q for q in raw if not any(other<q for other in raw)}


@dataclass(frozen=True)
class Graph:
    incidence: sparse.csc_matrix
    supply: sparse.csr_matrix
    component: np.ndarray


def topology(rules,mapping,n):
    catalogue = {}
    reaction,enzyme = [],[]
    for i,rule in enumerate(rules):
        if rule is None or any(g not in mapping for g in rule_genes(rule)):
            continue
        options = sorted(tuple(sorted(mapping[g] for g in branch)) for branch in alternatives(rule))
        for subunits in options:
            reaction.append(i)
            enzyme.append(catalogue.setdefault(subunits,len(catalogue)))
    suppliers = sparse.csr_matrix((np.ones(len(reaction)),(reaction,enzyme)),
                                  shape=(len(rules),len(catalogue)))
    rows,cols = zip(*((g,j) for group,j in catalogue.items() for g in group))
    uses = sparse.csc_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,len(catalogue)))
    _,component = sparse.csgraph.connected_components(uses.T@uses,directed=False)
    return Graph(uses,suppliers,component)


def bottlenecks(a,amount,x,scale):
    """Witness the max-min solution by an exhausted constraint for every user."""
    remainder = (amount-a@x)/amount
    if np.min(remainder)<-1.e-9 or np.min(x)<=0. or not np.isfinite(x).all():
        return False
    fraction = x/scale
    largest = np.max(a*fraction,axis=1)
    witness = ((abs(remainder)<1.e-9)[:,None] & (a>0)
               & (largest[:,None]<=fraction[None,:]*(1.+1.e-9)))
    return bool(witness.any(axis=0).all())


def allocate(a,amount,scale):
    """Progressive filling freezes every assembly sharing an exhausted subunit."""
    if (a.shape!=(len(amount),len(scale)) or not np.isfinite(amount).all()
            or np.min(amount)<=0 or not np.isfinite(scale).all() or np.min(scale)<=0
            or not np.all((a==1)|(a==0)) or not a.any(0).all()):
        raise ValueError('Invalid subunit inventory')
    active = np.ones(len(scale),bool)
    x = np.zeros(len(scale))
    while active.any():
        growth = scale*active
        rate = a@growth
        room = np.maximum(0.,amount-a@x)
        limits = np.divide(room,rate,out=np.full_like(rate,np.inf,dtype=float),where=rate>0.)
        first = int(limits.argmin())
        x += limits[first]*growth
        active[a[first]>0] = False
    if not bottlenecks(a,amount,x,scale):
        raise ArithmeticError('No bottleneck certificate')
    return x


def copy_support(g,copies):
    valid = np.isfinite(copies)&(copies>0.)
    bad = np.asarray(g.incidence.T@(~valid).astype(float))>0.
    keep = ~np.isin(g.component,np.unique(g.component[bad]))
    confirmed = (g.supply.getnnz(1)>0)&((g.supply@(~keep).astype(float))==0.)
    return keep,confirmed


def stocks(g,amounts,absolute=False,keep=None):
    """Assign one stock per enzyme, shared across every reaction it can supply."""
    matrix = g.incidence
    if keep is None:
        keep = np.ones(len(g.component),bool)
    independent = np.minimum.reduceat(amounts[:,matrix.indices],matrix.indptr[:-1],axis=1)
    if not np.isfinite(independent[:,keep]).all() or (independent[:,keep]<=0).any():
        raise ValueError('Missing subunit in an eligible component')
    independent[:,~keep] = np.nan
    joint = independent.copy()
    size = np.bincount(g.component)
    for k in np.flatnonzero(size>1):
        ids = np.flatnonzero(g.component==k)
        if not keep[ids].any():
            continue
        if not keep[ids].all():
            raise ValueError('Partially supported component')
        block = matrix[:,ids]
        genes = np.unique(block.indices)
        incidence = block[genes].toarray()
        for i,row in enumerate(amounts[:,genes]):
            scale = np.ones(len(ids)) if absolute else independent[i,ids]
            joint[i,ids] = allocate(incidence,row,scale)
    return joint,independent


def capacities(g,joint):
    totals = (g.supply@joint.T).T
    output = np.full_like(totals,np.nan)
    valid = np.isfinite(totals).all(0)&(g.supply.getnnz(1)>0)
    if (totals[:,valid]<=0).any():
        raise ArithmeticError('Nonpositive inventory')
    output[:,valid] = np.log2(totals[:,valid]/totals[0,valid])
    return output
