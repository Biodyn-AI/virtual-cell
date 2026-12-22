"""Fit the registered p21 calibration stack with within-well, held-fold predictions."""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata
from repeat_p21_phase_occupancy import projection
from repeat_p27_predict import corrected,direct

MEMBERS=('prb','inverse_prb','dna','inverse_dna','area','inverse_area',
         'pooled_quadratic_4','local_quadratic_4','pooled_spline_4','local_spline_4','extra_average')
NOMINEE='stack_intact_nominee'


def percentiles(values,wells):
    out=np.empty_like(values,dtype=float)
    for well in np.unique(wells):
        rows=wells==well
        out[rows]=(rankdata(values[rows],axis=0)-.5)/rows.sum()
    return out


def convex_weights(inputs,target,row_weight,prior,penalty):
    # This is a convex quadratic on the probability simplex. Eliminate the large cell
    # dimension before optimization so one iteration depends only on the member count.
    gram=inputs.T@(inputs*row_weight[:,None])+penalty*np.eye(inputs.shape[1])
    cross=inputs.T@(target*row_weight)+penalty*prior
    fun=lambda w:float(w@gram@w-2*cross@w)
    jac=lambda w:2*(gram@w-cross)
    sol=minimize(fun,prior,jac=jac,method='SLSQP',bounds=[(0.,1.)]*len(prior),
                 constraints=[dict(type='eq',fun=lambda w:w.sum()-1.,jac=lambda w:np.ones_like(w))],
                 options={'ftol':1e-12,'maxiter':600})
    if not sol.success or abs(sol.x.sum()-1.)>1e-7 or sol.x.min()<-1e-8:raise ValueError(sol.message)
    w=np.maximum(sol.x,0)
    return w/w.sum()


def adaptive(oof,query,y,t,h,names):
    train=percentiles(oof,t);q=percentiles(query,h)
    count=len(names);origin=np.full(count,1/count);levels=np.unique(t)
    row=np.zeros(len(y))
    for k in levels:row[t==k]=1./(len(levels)*(t==k).sum())
    pooled=convex_weights(train,y,row,origin,.005)
    shared=q@pooled;local=np.empty(len(q));winner=np.empty(len(q))
    empirical=np.square(train-y[:,None]);best=int(np.argmin(row@empirical))
    info=dict(members=list(names),pooled=pooled.tolist(),pooled_winner=names[best],local={},local_winner={})
    for k in np.unique(h):
        tr=t==k;held=h==k
        w=convex_weights(train[tr],y[tr],np.full(tr.sum(),1/tr.sum()),pooled,.10)
        local[held]=q[held]@w
        j=int(np.argmin(empirical[tr].mean(axis=0)))
        winner[held]=q[held,j];info['local'][k]=w.tolist();info['local_winner'][k]=names[j]
    return dict(nominee=.5*(shared+local),pooled=shared,local=local,uniform=q@origin,
                pooled_winner=q[:,best],local_winner=winner),info


def bases(x,y,q,t,h,priors,query_priors):
    levels=np.unique(t)
    pooled=direct(x,y,q,t,h,levels);local={n:np.empty(len(q)) for n in pooled}
    for k in np.unique(h):
        tr=t==k;held=h==k
        b=direct(x[tr],y[tr],q[held],t[tr],h[held],[])
        for name,value in b.items():local[name][held]=value
    outputs={'constant':np.full(len(q),.5)}
    for j,k in enumerate(('prb','dna','area')):
        outputs[k]=q[:,j];outputs['inverse_'+k]=1-q[:,j]
    for name in pooled:
        outputs['pooled_'+name]=pooled[name];outputs['local_'+name]=local[name]
        outputs[name+'_average']=.5*(pooled[name]+local[name])
    empirical=tuple(outputs)
    for k in ('intact','clearance_disabled','p53_disabled','flat'):
        estimates=corrected(x,y,q,t,h,priors[k],query_priors[k])
        for stage,p in estimates.items():
            name=k+'_'+stage;outputs[name]=p;outputs[name+'_blend']=.5*(p+outputs['extra_average'])
    return outputs,empirical


def estimate(x,raw,q,t,h,folds,states,phase):
    n=len(x);history=np.vstack([x,q]);priors={k:projection(history,v,phase) for k,v in states.items()}
    priors['flat']=np.full(len(history),.5)
    y=percentiles(raw,t)
    outf={}
    # Fold labels originate in the pristine eligibility roster. Missing labels leave
    # holes, so they cannot move any receiver or make its own fold more favorable.
    for fold in range(4):
        validation=np.flatnonzero(folds==fold);training=np.flatnonzero(folds!=fold)
        if not len(validation):continue
        model,_=bases(x[training],percentiles(raw[training],t[training]),x[validation],t[training],t[validation],
                      {k:v[training] for k,v in priors.items()},{k:v[validation] for k,v in priors.items()})
        for name,value in model.items():
            if name not in outf:outf[name]=np.full(n,np.nan)
            outf[name][validation]=value
    bank,empirical=bases(x,y,q,t,h,{k:v[:n] for k,v in priors.items()},{k:v[n:] for k,v in priors.items()})
    if set(bank)!=set(outf) or not np.isfinite(np.array(list(outf.values()))).all():raise ValueError('Missing held-fold prediction')
    contrasts={name:(*MEMBERS,name+'_both') for name in ('intact','clearance_disabled','p53_disabled','flat')}
    contrasts['without_molecular']=MEMBERS
    contrasts['full_empirical']=empirical
    info={}
    for name,members in contrasts.items():
        fit=np.column_stack([outf[k] for k in members]);test=np.column_stack([bank[k] for k in members])
        obj,info[name]=adaptive(fit,test,y,t,h,members)
        bank.update({'stack_'+name+'_'+k:v for k,v in obj.items()})
    if len(bank)!=129:raise ValueError(('Incorrect comparison roster',len(bank)))
    return bank,info,outf
