"""Exact sparse restrictions and conditional four-owner feasible-region proofs.

This module never invokes a solver. In particular, restricting support cannot
prove infeasibility of the original network. All feasible-point claims require
lifting and checking the full original sparse operator and native bounds.
"""

from dataclasses import dataclass
from fractions import Fraction as F
import math
from numbers import Integral

import numpy as np


def _exact(value):
    if isinstance(value,bool): raise ValueError('Boolean quantity is not supported')
    if isinstance(value,F): return value
    if isinstance(value,Integral): return F(int(value))
    if isinstance(value,float) and math.isfinite(value): return F(*value.as_integer_ratio())
    raise ValueError('Use exact rationals, integers or finite binary64 values')


@dataclass(frozen=True)
class SparseOperator:
    row_ids: tuple
    column_ids: tuple
    rows: tuple
    bounds: tuple
    rhs: tuple


def from_csr(matrix,bounds,row_ids,column_ids,*,rhs=None):
    """Preserve the final supplied CSR binary64 coefficients, without densifying."""
    if (getattr(matrix,'format',None)!='csr' or matrix.dtype!=np.dtype('float64')
            or not matrix.has_canonical_format or matrix.nnz>200000
            or not np.all(np.isfinite(matrix.data))):
        raise ValueError('Canonical bounded finite binary64 CSR required')
    m,n=matrix.shape; row_ids,column_ids=tuple(row_ids),tuple(column_ids)
    if (not 1<=m<=20000 or not 1<=n<=20000 or len(row_ids)!=m or len(column_ids)!=n
            or len(set(row_ids))!=m or len(set(column_ids))!=n
            or any(not isinstance(x,str) or not x for x in row_ids+column_ids)):
        raise ValueError('Complete unique source row/column identities required')
    limits=tuple(tuple(_exact(x) for x in pair) for pair in bounds)
    target=(F(0),)*m if rhs is None else tuple(_exact(x) for x in rhs)
    if len(limits)!=n or any(len(pair)!=2 or pair[0]>pair[1] for pair in limits) or len(target)!=m:
        raise ValueError('Complete finite ordered native bounds and RHS required')
    rows=[]
    for i in range(m):
        rows.append(tuple((int(matrix.indices[k]),_exact(float(matrix.data[k])))
            for k in range(matrix.indptr[i],matrix.indptr[i+1]) if matrix.data[k]!=0))
    return SparseOperator(row_ids,column_ids,tuple(rows),limits,target)


def _indices(indices,n):
    indices=tuple(indices)
    if (any(isinstance(i,bool) or not isinstance(i,Integral) for i in indices)
            or any(not 0<=i<n for i in indices) or tuple(sorted(set(indices)))!=indices):
        raise ValueError('Sorted unique in-range source columns required')
    return tuple(int(i) for i in indices)


def support_union(operator,saved_vectors):
    """Keep EVERY saved nonzero, with no tolerance, plus compulsory columns."""
    saved=np.asarray(saved_vectors)
    if (saved.dtype!=np.dtype('float64') or saved.ndim!=2
            or saved.shape[1]!=len(operator.column_ids) or not len(saved)
            or not np.all(np.isfinite(saved))):
        raise ValueError('Complete finite native binary64 saved vectors required')
    selected=set(np.flatnonzero(np.any(saved!=0,axis=0)).tolist())
    selected.update(i for i,(lo,hi) in enumerate(operator.bounds) if not lo<=0<=hi)
    return tuple(sorted(selected))


def restrict_operator(operator,allowed):
    """Fix outside columns to zero and drop only resulting zero=zero rows."""
    allowed=_indices(allowed,len(operator.column_ids)); selected=set(allowed)
    if any(not lo<=0<=hi for i,(lo,hi) in enumerate(operator.bounds) if i not in selected):
        raise ValueError('Cannot fix a forced nonzero native column to zero')
    mapping={old:new for new,old in enumerate(allowed)}
    rows,kept,dropped=[],[],[]
    for i,(row,rhs) in enumerate(zip(operator.rows,operator.rhs)):
        reduced=tuple((mapping[j],value) for j,value in row if j in mapping)
        if reduced: rows.append(reduced);kept.append(i)
        elif rhs: raise ValueError('A zero-coefficient row with nonzero RHS cannot be dropped')
        else: dropped.append(i)
    restricted=SparseOperator(tuple(operator.row_ids[i] for i in kept),
        tuple(operator.column_ids[i] for i in allowed),tuple(rows),
        tuple(operator.bounds[i] for i in allowed),tuple(operator.rhs[i] for i in kept))
    return {'operator':restricted,'allowed':allowed,'kept_rows':tuple(kept),'dropped_rows':tuple(dropped)}


def lift_flux(values,allowed,native_columns):
    allowed=_indices(allowed,native_columns);values=tuple(_exact(x) for x in values)
    if len(values)!=len(allowed): raise ValueError('Reduced flux/column count differs')
    lifted=[F(0)]*native_columns
    for i,value in zip(allowed,values): lifted[i]=value
    return tuple(lifted)


def verify_flux(operator,values,*,allowed):
    """Check every full source row/bound and every excluded literal zero."""
    values=tuple(_exact(x) for x in values)
    allowed=set(_indices(allowed,len(operator.column_ids)))
    if len(values)!=len(operator.column_ids): raise ValueError('Complete lifted source flux required')
    for j,(value,(lo,hi)) in enumerate(zip(values,operator.bounds)):
        if not lo<=value<=hi or (j not in allowed and value!=0):
            raise ValueError('Native bound or restricted literal-zero failure: '+operator.column_ids[j])
    for name,row,rhs in zip(operator.row_ids,operator.rows,operator.rhs):
        if sum(coefficient*values[j] for j,coefficient in row)!=rhs:
            raise ValueError('Exact full-source balance failure: '+name)
    return {'full_source_exact_feasibility':True,'nonzero_fluxes':sum(value!=0 for value in values)}


def _owners(pairs,n):
    pairs=tuple(tuple(pair) for pair in pairs);flat=tuple(i for pair in pairs for i in pair)
    if (len(pairs)!=4 or any(len(pair)!=2 for pair in pairs) or len(set(flat))!=8
            or any(isinstance(i,bool) or not isinstance(i,Integral) or not 0<=i<n for i in flat)):
        raise ValueError('Four disjoint native task/delivery pairs required')
    return pairs


def _ceilings(values):
    values=tuple(_exact(x) for x in values)
    if len(values)!=4 or any(x<=0 for x in values): raise ValueError('Four positive exact owner ceilings required')
    return values


def si_ceilings(source_mol_s):
    """New recipe: exact source binary64 ×3,600,000 / exact100pg=1e-10g."""
    return tuple(x*3600000/F(1,10**10) for x in _ceilings(source_mol_s))


def axis_bounds(operator,pairs,ceilings,index):
    pairs=_owners(pairs,len(operator.column_ids));ceilings=_ceilings(ceilings)
    if isinstance(index,bool) or not isinstance(index,Integral) or not 0<=index<4:
        raise ValueError('One of the four owner axes is required')
    bounds=list(operator.bounds)
    for owner,pair in enumerate(pairs):
        value=4*ceilings[owner] if owner==index else F(0)
        for j in pair:
            if not bounds[j][0]<=value<=bounds[j][1]: raise ValueError('Axis would relax a native bound')
            bounds[j]=(value,value)
    return tuple(bounds)


def certify_axes(operator,baseline,axes,pairs,ceilings,allowed):
    """Certify common baseline plus four full-source4×ceiling axis points."""
    pairs=_owners(pairs,len(operator.column_ids));ceilings=_ceilings(ceilings)
    baseline=tuple(_exact(x) for x in baseline)
    axes=tuple(tuple(_exact(x) for x in point) for point in axes)
    if len(axes)!=4: raise ValueError('Four full-source axis points required')
    verify_flux(operator,baseline,allowed=allowed)
    if any(baseline[j]!=0 for pair in pairs for j in pair): raise ValueError('Common baseline must have zero event births/deliveries')
    for owner,point in enumerate(axes):
        verify_flux(operator,point,allowed=allowed)
        for other,pair in enumerate(pairs):
            expected=4*ceilings[owner] if owner==other else F(0)
            if any(point[j]!=expected for j in pair): raise ValueError('Axis scale, delivery or cross-owner offset differs')
    return {'full_source_exact_feasibility':True,'baseline_all_fluxes_zero':not any(baseline),
        'axis_multiplier':4,'independent_owners':4,
        'proof':'For0<=q_i<=B_i, lambda_i=q_i/(4B_i)>=0 and sum(lambda_i)<=1; the remaining weight multiplies the common zero-event baseline. Linearity and common bounds preserve feasibility.',
        'capacity_maximum_or_physiology_claim':False}


def rectangle_witness(baseline,axes,ceilings,requested):
    """Exact convex interpolation AFTER the full axis certificate has passed."""
    ceilings=_ceilings(ceilings);requested=tuple(_exact(x) for x in requested)
    if len(requested)!=4 or any(not 0<=q<=b for q,b in zip(requested,ceilings)):
        raise ValueError('Request lies outside the declared independent rectangle')
    baseline=tuple(_exact(x) for x in baseline)
    axes=tuple(tuple(_exact(x) for x in point) for point in axes)
    if len(axes)!=4 or any(len(point)!=len(baseline) for point in axes): raise ValueError('Common full dimensions required')
    weights=tuple(q/(4*b) for q,b in zip(requested,ceilings))
    return tuple(base+sum(w*(point[j]-base) for w,point in zip(weights,axes)) for j,base in enumerate(baseline))


def sparse_lp(operator,*,bounds=None,line_width=100):
    """Prepare a zero-objective sparse MAX LP; NEVER invoke an optimizer."""
    limits=operator.bounds if bounds is None else tuple(tuple(_exact(x) for x in pair) for pair in bounds)
    if not operator.rows or not operator.column_ids or len(limits)!=len(operator.column_ids):
        raise ValueError('Nonempty sparse projected operator and complete bounds required')
    if any(len(pair)!=2 or pair[0]>pair[1] or pair[0]<old[0] or pair[1]>old[1]
           for pair,old in zip(limits,operator.bounds)): raise ValueError('Export bounds may only restrict native bounds')
    def wrap(prefix,terms,suffix=''):
        lines=[];line=prefix
        for i,term in enumerate(terms):
            required=len(term)+1+(len(suffix)+1 if i==len(terms)-1 else 0)
            if len(line)+required>line_width and line!=prefix: lines.append(line);line=' '
            line+=' '+term
        if suffix: line+=' '+suffix
        return lines+[line]
    lines=['Maximize',*wrap(' obj:',['+ 0 x'+str(j) for j in range(len(operator.column_ids))]),'Subject To']
    for i,(row,rhs) in enumerate(zip(operator.rows,operator.rhs)):
        terms=[('-' if value<0 else '+')+' '+str(abs(value))+' x'+str(j) for j,value in row]
        lines.extend(wrap(' r'+str(i)+':',terms,'= '+str(rhs)))
    lines.append('Bounds')
    lines.extend(' '+str(lo)+' <= x'+str(j)+' <= '+str(hi) for j,(lo,hi) in enumerate(limits))
    return '\n'.join(lines+['End',''])
