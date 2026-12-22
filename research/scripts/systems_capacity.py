"""Study 630. Conditional enzyme indices and an illustrative unit-cost consistency check."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import warnings

import numpy as np
import scipy
from scipy import sparse
from scipy.optimize import linprog, OptimizeWarning

from scripts.systems_metabolic_verify import read_regp, evaluate_text, check_flux
from vhcell.systems_metabolic import load_model, rule_genes, PINS


ATLAS='76e14ddd6fca9a825ed1c05b23a8cd18686de99632b64228cc871156573efd62'
PROTEINS='bf0d68f9a8dfba3aa2e05078a50775330265b36947b445f0e1474b0e999667f3'
PLAN='74638caa3a68ac35bc423ac4478ac252062457a393d9dbf0f773f6686b4545e5'
METABOLIC='c46a3d6f9622ea21c167a4be3dc67a7b14e7da760eb5305f2c8e5782fc10de5e'
REPLAY='c9be604138eba58af0a229a0b2e7322d33ef25f92788e4bed73723718c024492'
ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verified(path,pin):
    if sha(path)!=pin:
        raise ValueError(f'Unrecognized file {path.name}')
    return path


def protein(path,pin,genes,minutes):
    with np.load(verified(path,pin),allow_pickle=False) as f:
        x=f['protein']
        if (not np.array_equal(f['genes'],genes) or not np.array_equal(f['minutes'],minutes)
                or x.shape!=(len(minutes),len(genes)) or not np.isfinite(x).all()
                or abs(x[0]).max()>1e-11):
            raise ValueError('Protein profile has a different roster, clock or initial state')
    return x


def bind(model,meta,incidence):
    """Match both source keys and independently recover strict GPR memberships."""
    genes,ids=meta['genes'],meta['ensembl']
    if (len(set(genes))!=len(genes) or len(genes)!=len(ids)
            or len(set(ids)-{''})!=np.count_nonzero(ids!='')):
        raise ValueError('Nonunique or misaligned coding axis')
    lookup={(g,e):i for i,(g,e) in enumerate(zip(genes,ids)) if e}
    mapping={e:lookup[g,e] for e,g in model.gene_symbols.items() if (g,e) in lookup}
    complete=meta['gpr_complete']
    direct=meta['modeled']
    groups={key:np.zeros_like(complete) for key in ('unique','direct','mixed','added')}
    cols=incidence.tocsc()
    if cols.shape!=(len(genes),len(model.rules)) or not np.all(cols.data==1):
        raise ValueError('Misaligned or nonbinary incidence')
    seen=set()
    for j,rule in enumerate(model.rules):
        leaves=set(rule_genes(rule))
        rows=sorted(mapping[g] for g in leaves if g in mapping)
        if (not np.array_equal(rows,sorted(cols.indices[cols.indptr[j]:cols.indptr[j+1]]))
                or complete[j]!=(bool(leaves) and len(rows)==len(leaves))):
            raise ValueError('Mismatched GPR or incomplete strict map')
        if not complete[j]:
            continue
        groups['unique'][j]=rule not in seen
        seen.add(rule)
        label='direct' if direct[rows].all() else 'mixed' if direct[rows].any() else 'added'
        groups[label][j]=True
    return mapping,{'all':complete,**groups}


def folds(rules,mapping,log,keep,alternative):
    """Outside the mask a mapped protein has fold 1. An unmapped leaf invalidates its rule."""
    if alternative not in ('mean','max'):
        raise ValueError('Unsupported aggregation')
    values=np.exp2(np.where(keep,log,0.))
    missing=np.full(len(log),np.nan)
    def visit(rule):
        if rule is None:
            return missing
        if isinstance(rule,str):
            return values[:,mapping[rule]] if rule in mapping else missing
        op,children=rule
        parts=[visit(child) for child in children]
        if op=='and':
            return np.minimum.reduce(parts)
        if op!='or':
            raise ValueError('Unknown operator')
        return np.maximum.reduce(parts) if alternative=='max' else np.mean(parts,axis=0)
    return np.column_stack([visit(rule) for rule in rules])


def changes(diff,mask,minutes):
    """Peak retains each reaction's sign at the first largest absolute deviation."""
    x=diff[:,mask]
    if x.shape[1]==0 or not np.isfinite(x).all():
        raise ValueError('Invalid comparison')
    peak=x[np.argmax(abs(x),axis=0),np.arange(x.shape[1])]
    for t,row in zip([*minutes,'peak'],[*x,peak],strict=True):
        yield dict(minutes=t,n=len(row),above_001=int(np.count_nonzero(abs(row)>.001)),above_01=int(np.count_nonzero(abs(row)>.01)),
                   positive=int(np.count_nonzero(row>.001)),negative=int(np.count_nonzero(row<-.001)),
                   mean_abs=float(abs(row).mean()),max_abs=float(abs(row).max()))


def costs(fold,mask):
    if not (np.isnan(fold[~mask]).all() and np.isfinite(fold[mask]).all() and np.all(fold[mask]>0)):
        raise ValueError('Capacity coverage or values changed')
    q=np.ones_like(fold,dtype=float)
    q[mask]=1./np.minimum(1.,fold[mask])
    return q


def boundary(model,q,v):
    """These masks may overlap. Only the floor is independent of the chosen witness."""
    lo,hi=model.lower,model.upper
    one=((model.S>0).getnnz(0)==0)^((model.S<0).getnnz(0)==0)
    forced=(lo>0)|(hi<0)
    fixed=lo==hi
    burden=q*abs(v)
    return dict(forced=int(forced.sum()),fixed=int(fixed.sum()),one_sided=int(one.sum()),
                floor=float(q@abs(np.clip(0.,lo,hi))),
                forced_cost=float(burden[forced].sum()),fixed_cost=float(burden[fixed].sum()),
                one_sided_cost=float(burden[one].sum()))


def lower_bound(model,q,y):
    # For any multiplier y the separable Lagrangian is minimized at a bound or zero.
    coeff=model.S.T@y
    def objective(v):
        return q*abs(v)-coeff*v
    lo,hi=model.lower,model.upper
    return float(np.minimum.reduce([objective(lo),objective(hi),objective(np.clip(0.,lo,hi))]).sum())


def solve(model,q,form):
    n=len(q)
    lo,hi=model.lower,model.upper
    if form=='split':
        eq=sparse.hstack([model.S,-model.S],format='csc')
        bounds=np.maximum(0.,np.column_stack([np.r_[lo,-hi],np.r_[hi,-lo]]))
        obj=np.tile(q,2)
        limits={}
    elif form=='epigraph':
        eye=sparse.eye(n,format='csc')
        eq=sparse.hstack([model.S,model.S*0.],format='csc')
        bounds=np.column_stack([np.r_[lo,np.zeros(n)],np.r_[hi,np.full(n,np.inf)]])
        obj=np.r_[np.zeros(n),q]
        limits=dict(A_ub=sparse.bmat([[eye,-eye],[-eye,-eye]],format='csc'),b_ub=np.zeros(2*n))
    else:
        raise ValueError('Unknown LP representation')
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore','Unrecognized options detected.*threads',category=OptimizeWarning)
        fit=linprog(obj,A_eq=eq,b_eq=np.zeros(eq.shape[0]),bounds=bounds,method='highs-ds',
                    options={'threads':1,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9},
                    **limits)
    if not fit.success:
        raise ArithmeticError(f'Failed consistency check, status {fit.status}')
    v=fit.x[:n]-fit.x[n:] if form=='split' else fit.x[:n]
    if not np.isclose(q@abs(v),fit.fun,atol=1e-8,rtol=1e-10):
        raise ArithmeticError('Unexplained objective discrepancy')
    return v,fit.eqlin.marginals


def assessment(model,q,v,y,reference,base):
    residual,violation=check_flux(model.S,model.lower,model.upper,v)
    value=float(q@abs(v))
    upper=float(q@abs(reference))
    # Every balance multiplier gives a valid bound. Tiny dual deviations at
    # an inactive wide box can be alleviated by a slight uniform contraction.
    raw=lower_bound(model,q,y)
    lower,scale=max((raw,1.),(lower_bound(model,q,y*(1.-1e-9)),1.-1e-9))
    tol=1e-8*max(1.,value)
    if (base<=0 or not np.isfinite([lower,value,upper,base]).all() or abs(value-lower)>tol
            or value<base-tol or value>upper+tol):
        raise ArithmeticError('Cost interval or optimality check failed')
    return dict(cost=value,raw_dual=raw,dual_scale=scale,dual=lower,dual_gap=abs(value-lower),fixed_witness=upper,
                change_pct=100.*(value/base-1.),residual=residual,violation=violation,
                **boundary(model,q,v))


def recheck(capacity,log,keep,alternative,mapping,text,complete):
    """Use the original MATLAB infix text and the independent 595 scalar evaluator."""
    if (not np.isnan(capacity[:,~complete]).all() or not (capacity[:,complete]>0).all()
            or np.max(abs(capacity[0,complete]-1.))>1.e-11):
        raise ArithmeticError('Capacity support or initial condition mismatch')
    gap=0.
    rules=[r for r,use in zip(text,complete,strict=True) if use]
    for current,row in zip(capacity[:,complete],log,strict=True):
        factors={g:2.**float(row[i]) if keep[i] else 1. for g,i in mapping.items()}
        expected=np.fromiter((evaluate_text(r,factors,alternative=='max') for r in rules),float,len(rules))
        gap=max(gap,float(abs(current/expected-1.).max()))
    if gap>1e-12 or not np.isfinite(capacity[:,complete]).all():
        raise ArithmeticError('Infix verification failed')
    return gap


def comparisons(profiles,groups,minutes):
    """No clock or model selection. Every contrast is in log2 capacity units."""
    for (mode,rule,mask),current in profiles.items():
        contrasts={'movement':np.log2(current)}
        if mode!='full':
            contrasts['versus_full']=np.log2(current/profiles['full',rule,mask])
        if rule=='max':
            contrasts['max_minus_mean']=np.log2(current/profiles[mode,'mean',mask])
        if mask=='all':
            contrasts['all_minus_original']=np.log2(current/profiles[mode,rule,'original'])
        if mask=='peer':
            contrasts['peer_minus_original']=np.log2(current/profiles[mode,rule,'original'])
            contrasts['all_minus_peer']=np.log2(profiles[mode,rule,'all']/current)
        for label,delta in contrasts.items():
            for scope,columns in groups.items():
                if scope not in ('all','unique') and mode!='full':
                    continue
                for stats in changes(delta,columns,minutes):
                    yield dict(mode=mode,rule=rule,mask=mask,contrast=label,scope=scope,**stats)


def consistency(model,profiles,complete,minutes):
    q=np.ones(len(complete))
    ref,mult=solve(model,q,'split')
    base=float(q@abs(ref))
    rows,primal,dual=[],[],[]
    def append(v,y,q,mask,rule,t,form):
        info=assessment(model,q,v,y,ref,base)
        if form=='epigraph' and abs(info['cost']-rows[-1]['cost'])>1e-8*max(1.,info['cost']):
            raise ArithmeticError('Different optima')
        rows.append(dict(index=len(rows),mask=mask,rule=rule,minutes=t,form=form,**info))
        primal.append(v)
        dual.append(y)
    append(ref,mult,q,'reference','unit',0,'split')
    append(*solve(model,q,'epigraph'),q,'reference','unit',0,'epigraph')
    for mask in ('all','original'):
        for rule in ('mean','max'):
            for t,fold in zip(minutes,profiles['full',rule,mask],strict=True):
                q=costs(fold,complete)
                append(*solve(model,q,'split'),q,mask,rule,t,'split')
                if (mask,rule,t)==('all','mean',minutes[-1]):
                    append(*solve(model,q,'epigraph'),q,mask,rule,t,'epigraph')
    return rows,np.array(primal),np.array(dual)


def write_rows(path,rows):
    rows=iter(rows)
    first=next(rows)
    with path.open('x') as out:
        writer=csv.DictWriter(out,fieldnames=first.keys())
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def archive(path,**arrays):
    with path.open('xb') as f:
        np.savez_compressed(f,**arrays)
    with np.load(path,allow_pickle=False) as saved:
        if set(saved)!=set(arrays):
            raise ArithmeticError('Output schema changed')
        for k,a in arrays.items():
            np.testing.assert_array_equal(a,saved[k])


def build(base,output):
    code={k:sha(ROOT/k) for k in ['scripts/systems_capacity.py','tests/test_systems_capacity.py',
                                   'tests/test_systems_capacity_issue.py']}
    code.update({'docs/systems_capacity_plan.md':PLAN,'src/vhcell/systems_metabolic.py':METABOLIC,
                 'scripts/systems_metabolic_verify.py':REPLAY})
    for k,pin in code.items():
        verified(ROOT/k,pin)
    def prior(key):
        return base/('2026-12-18-systems-'+key)
    sources=prior('metabolic')/'sources'
    atlas=prior('atlas')/'issued'
    upstream=prior('proteostasis')/'issued'
    receipt=json.loads(verified(upstream/'issued.json',PROTEINS).read_bytes())
    meta_pins=json.loads(verified(atlas/'issued.json',ATLAS).read_bytes())['files']
    def atlas_input(file):
        return verified(atlas/file,meta_pins[file])
    with np.load(atlas_input('metadata.npz')) as arrays:
        m=dict(arrays)
    model=load_model(sources,context='mcf10a')
    prior_raw=read_regp(sources)
    minutes=receipt['minutes']
    if (receipt['atlas']!=ATLAS or receipt['nominee']!='full' or len(receipt['files'])!=17
            or minutes!=[0,5,10,15,20,30,40,60,90,120,180,240,300,480,1440,2880]
            or tuple(m['reaction_ids'])!=model.reaction_ids or prior_raw['reactions']!=list(model.reaction_ids)
            or prior_raw['metabolites']!=list(model.metabolite_ids)
            or (model.S!=prior_raw['matrix']).nnz or prior_raw['genes']!=model.gene_symbols
            or not np.array_equal(prior_raw['lower'],model.lower)
            or not np.array_equal(prior_raw['upper'],model.upper)):
        raise ValueError('Unexpected design or stoichiometry')
    tree=json.loads(atlas_input('gpr_rules.json').read_bytes())
    if list(tree)!=list(model.reaction_ids) or list(tree.values())!=json.loads(json.dumps(model.rules)):
        raise ValueError('Different or reordered GPR trees')
    mapping,groups=bind(model,m,sparse.load_npz(atlas_input('gpr.npz')))
    direct=m['modeled']
    peer=(~direct)&(m['pathway_reachable']|m['gpr_reachable'])
    masks={'all':np.ones_like(direct),'original':direct,'peer':direct|peer}
    if (len(mapping),groups['all'].sum(),direct.sum(),peer.sum())!=(1659,5518,6486,5482):
        raise ValueError('Unexpected coverage')
    source_indices=list(mapping.values())
    support={'n':len(mapping),'direct':int(direct[source_indices].sum()),'peer':int(peer[source_indices].sum()),
             'other':int((~masks['peer'][source_indices]).sum())}
    print('Strict proteins',support,'reactions',{k:int(v.sum()) for k,v in groups.items()},flush=True)
    profiles={}
    checks={}
    for file,pin in receipt['files'].items():
        mode=Path(file).stem
        x=protein(upstream/file,pin,m['genes'],minutes)
        gap=0.
        for rule in ('mean','max'):
            for key,mask in masks.items():
                if key=='peer' and (mode,rule)!=('full','mean'):
                    continue
                f=folds(model.rules,mapping,x,mask,rule)
                gap=max(gap,recheck(f,x,mask,rule,mapping,prior_raw['rules'],groups['all']))
                if mode=='zero' and np.nanmax(abs(f-1.))>1e-11:
                    raise ArithmeticError('Equilibrium failed')
                profiles[mode,rule,key]=f
        checks[mode]=gap
        print('Replayed',mode,gap,flush=True)
    rows,v,y=consistency(model,profiles,groups['all'],minutes)
    print('Verified',len(rows),'optimizations, reference cost',rows[0]['cost'],flush=True)
    output.mkdir()
    archive(output/'capacity.npz',minutes=minutes,reaction_ids=m['reaction_ids'],
            keys=np.array(list(profiles)),folds=np.stack(list(profiles.values())),**groups)
    archive(output/'witnesses.npz',flux=v,multipliers=y,reaction_ids=m['reaction_ids'],
            metabolite_ids=model.metabolite_ids)
    write_rows(output/'effects.csv',comparisons(profiles,groups,minutes))
    write_rows(output/'consistency.csv',rows)
    for k,pin in code.items():
        verified(ROOT/k,pin)
    report=dict(study=630,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                code=code,atlas=ATLAS,proteins=PROTEINS,metabolic={k:PINS[k] for k in ('human1_genes.tsv','mcf10a_regp20.mat')},
                profiles=len(profiles),gene_support=support,groups={k:int(v.sum()) for k,v in groups.items()},
                max_relative_gap=checks,solves=len(rows),max_dual_gap=max(r['dual_gap'] for r in rows),
                max_residual=max(r['residual'] for r in rows),max_violation=max(r['violation'] for r in rows),
                files={p.name:sha(p) for p in sorted(output.iterdir())})
    with (output/'issued.json').open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print('Issued',sha(output/'issued.json'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base',type=Path,help='USB analyses directory')
    parser.add_argument('output',type=Path,help='New output directory')
    build(**vars(parser.parse_args()))
