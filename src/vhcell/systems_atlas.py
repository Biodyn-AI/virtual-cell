"""Sparse human evidence layers, identity checks and unsigned peer summaries."""
from collections import Counter, defaultdict
from graphlib import TopologicalSorter

import numpy as np
from scipy import sparse

from .systems_metabolic import rule_genes


def unique_index(pairs):
    """Keep nonempty identifiers pointing to a single coding gene."""
    links=defaultdict(set)
    for name,i in pairs:
        if name:
            links[name].add(i)
    return {key:next(iter(rows)) for key,rows in links.items() if len(rows)==1}


def binary(edges, shape):
    pairs=sorted(set(edges))
    if not pairs:
        return sparse.csr_matrix(shape,dtype=float)
    rows,cols=zip(*pairs)
    return sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=shape)


def signed(genes, edges):
    """Source keys are (sender, recipient), storage is (recipient, sender)."""
    index={name:i for i,name in enumerate(genes)}
    if len(index)!=len(genes) or any(g not in index for edge in edges for g in edge):
        raise ValueError('Unknown or repeated symbol')
    rows=[index[recipient] for sender,recipient in edges]
    cols=[index[sender] for sender,recipient in edges]
    values=np.array(list(edges.values()),float)
    if not np.isfinite(values).all() or np.any(values==0.):
        raise ValueError('Signed coefficients must be finite and nonzero')
    return sparse.csr_matrix((values,(rows,cols)),shape=(len(index),)*2)


def hierarchy(ids,edges,members):
    idx={key:i for i,key in enumerate(ids)}
    if len(idx)!=len(ids) or set(members)-idx.keys() or len(set(edges))!=len(edges):
        raise ValueError('Duplicate or unmatched pathway key')
    parents={key:set() for key in ids}
    for parent,child in edges:
        if parent not in idx or child not in idx:
            raise ValueError('Missing pathway endpoint')
        if not members.get(child,set())<=members.get(parent,set()):
            raise ValueError('Child set not contained in its parent')
        parents[child].add(parent)
    shortest=np.zeros(len(ids),int)
    longest=np.zeros(len(ids),int)
    for node in TopologicalSorter(parents).static_order():
        above=[idx[p] for p in parents[node]]
        if above:
            shortest[idx[node]]=1+shortest[above].min()
            longest[idx[node]]=1+longest[above].max()
    matrix=binary(((idx[p],idx[c]) for p,c in edges),(len(ids),len(ids)))
    return matrix,shortest,longest


def reaction_bindings(model,genes,ensembl):
    """Preserve unmatched GPR leaves explicitly. A partial match is never a complete rule."""
    by_id=unique_index((name,i) for i,name in enumerate(ensembl))
    by_symbol={g:i for i,g in enumerate(genes)}
    if len(by_symbol)!=len(genes) or len(genes)!=len(ensembl) or len(model.reaction_ids)!=len(model.rules):
        raise ValueError('Misaligned gene or reaction axes')
    joins={}
    for leaf,symbol in model.gene_symbols.items():
        s,e=by_symbol.get(symbol,-1),by_id.get(leaf,-1)
        joins[leaf]=dict(ensembl=leaf,symbol=symbol,symbol_index=s,ensembl_index=e,both=s if s==e else -1)
    pairs={k:[] for k in ('gpr','gpr_symbol','gpr_ensembl')}
    complete=[]
    for j,rule in enumerate(model.rules):
        members=[joins[g] for g in set(rule_genes(rule))]
        complete.append(bool(members) and all(rec['both']>=0 for rec in members))
        for key,field in zip(pairs,('both','symbol_index','ensembl_index')):
            pairs[key].extend((rec[field],j) for rec in members if rec[field]>=0)
    shape=len(genes),len(complete)
    return {k:binary(edges,shape) for k,edges in pairs.items()},np.asarray(complete),list(joins.values())


def basal_values(rows,catalog,protein):
    """Apply 606 identity rules to raw channels before any rank transformation."""
    symbols=Counter(g for _,g,_ in rows)
    identifiers=Counter(i for i,_,_ in rows)
    matched={}
    for key,g,v in rows:
        if g not in catalog or symbols[g]!=1:
            continue
        ensembl,accessions=catalog[g]
        if protein:
            if key.partition('-')[0] not in accessions:
                continue
        elif not key or key!=ensembl or identifiers[key]!=1:
            continue
        value=float(v)
        if protein and (not np.isfinite(value) or value<=0):
            continue
        if not np.isfinite(value) or value<0:
            raise ValueError('Nonfinite or negative RNA evidence')
        matched[g]=value
    return np.array([matched.get(g,np.nan) for g in catalog])


def representatives(matrix,complete):
    """Canonical source column per unique complete set. Empty or incomplete columns get −1."""
    cols=matrix.tocsc(copy=True)
    cols.sort_indices()
    size=cols.getnnz(axis=0)
    first=np.full(cols.shape[1],-1,dtype=int)
    lookup={}
    for j in np.flatnonzero(complete & (size>0)):
        rows=tuple(cols.indices[cols.indptr[j]:cols.indptr[j+1]])
        first[j]=lookup.setdefault(rows,j)
    use=(first==np.arange(len(size))) & (size>=2) & (size<=300)
    return first,use


def shuffled(matrix,modeled,selected,seed):
    """Permute complete profiles without changing degree, coverage or seed counts per column."""
    rng=np.random.default_rng(seed)
    buckets=defaultdict(list)
    for i,group in enumerate(zip(modeled,matrix.getnnz(1),matrix[:,selected].getnnz(1),strict=True)):
        buckets[group].append(i)
    order=np.arange(len(modeled))
    for k in sorted(buckets):
        rows=buckets[k]
        order[rows]=rng.permutation(rows)
    return matrix[order],order


def peer_mean(membership,values,available):
    """Return a gene-major mean and support mass using other available members only.

    Pass a binary sparse matrix with selected columns, a vector or gene-by-channel
    array, and one Boolean source mask. Rows without eligible peers return NaN.
    This is unsigned co-membership. No regulatory direction is assumed.
    """
    b=sparse.csr_matrix(membership,dtype=float)
    x=np.asarray(values,dtype=float)
    observed=np.asarray(available)
    if (x.ndim not in (1,2) or x.shape[0]!=b.shape[0] or observed.shape!=(len(x),)
            or observed.dtype!=np.bool_ or not np.isfinite(x[observed]).all()
            or np.any(b.data!=1) or not b.has_canonical_format):
        raise ValueError('Expected binary memberships and aligned finite sources')
    n=b.getnnz(axis=0)
    weights=np.divide(1.,n-1,out=np.zeros(len(n)),where=n>1)
    diagonal=b@weights
    source=np.column_stack([observed,x])
    source[~observed]=0.
    total=b@(weights[:,None]*(b.T@source))-diagonal[:,None]*source
    support=np.where(total[:,0]>1e-12,total[:,0],0.)
    values=np.divide(total[:,1:],support[:,None],out=np.full_like(total[:,1:],np.nan),
                     where=support[:,None]>0)
    return (values[:,0] if x.ndim==1 else values),support
