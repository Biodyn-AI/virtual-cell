"""Combine earlier-issued Nutlin forecasts after their historical target clocks mature."""
import io
import sys
import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def mature(origin):
    return [n for n in (11,13,15,16) if n+2<origin]


def convex(residuals, field_weights, clock_weights, worst):
    # Residuals are prediction minus measured values, normalized by each original
    # early scale. Slack per nucleus makes absolute loss an exact linear program.
    residual=np.concatenate(residuals);n,m=residual.shape
    slopes=sparse.csr_matrix(residual);identity=sparse.eye(n,format="csr")
    constraints=sparse.vstack([sparse.hstack([slopes,-identity]),sparse.hstack([-slopes,-identity])],format="csr")
    rhs=np.zeros(2*n);dimensions=m+n
    if worst:
        constraints=sparse.hstack([constraints,sparse.csr_matrix((2*n,1))],format="csr")
        extra=[];start=0
        for err,weight in zip(residuals,field_weights,strict=True):
            reference=max(np.min(weight@abs(err)),1e-8)
            row=np.zeros(dimensions+1)
            row[m+start:m+start+len(weight)]=weight
            row[-1]=-reference
            extra.append(row);start+=len(weight)
        constraints=sparse.vstack([constraints,sparse.csr_matrix(extra)],format="csr")
        rhs=np.r_[rhs,np.zeros(len(extra))];objective=np.r_[np.zeros(dimensions),1.]
    else:
        objective=np.r_[np.zeros(m),np.concatenate([w*v for w,v in zip(clock_weights,field_weights,strict=True)])]
    equality=np.zeros((1,len(objective)));equality[0,:m]=1
    solution=linprog(objective,A_ub=constraints,b_ub=rhs,A_eq=equality,b_eq=[1.],
                     bounds=[(0,.5)]*m+[(0,None)]*(len(objective)-m),method="highs")
    if not solution.success:raise ValueError(solution.message)
    return solution.x[:m]


def width(z):
    spread=np.ptp(np.percentile(z,[10,90],axis=1),axis=0)
    positive=spread[spread>0]
    return np.maximum(spread,max(1e-10,.1*np.median(positive)) if len(positive) else 1.)


def weighted_median(values,weights):
    order=np.argsort(values,kind="stable")
    return values[order][np.searchsorted(np.cumsum(weights[order]),.5*weights.sum())]


def predict(z,fields,bank,n,period):
    old=mature(n)
    if not old:raise ValueError("No previous training target is observable")
    weights=np.array([1/(len(np.unique(fields))*sum(fields==level)) for level in fields])
    error=[(bank["n"+str(k)]-z[:,k+2,None])/width(z[:,:k])[:,None] for k in old]
    per=[weights@abs(v) for v in error];risk=np.mean(per,axis=0)
    m=len(risk);uniform=np.full(len(old),1/len(old))
    circular=2*np.pi*(n-np.asarray(old))*40/period
    by_phase=np.exp(2*np.cos(circular));by_phase/=by_phase.sum()
    best=np.zeros(m);best[np.argmin(risk)]=1
    top=np.zeros(m);top[np.argsort(risk,kind="stable")[:8]]=.125
    soft=np.exp(-5*(risk-risk.min())/max(np.median(risk),1e-8));soft/=soft.sum()
    rules={"past_best":(best,uniform),"top_eight":(top,uniform),"risk_weighted":(soft,uniform),
           "balanced_stack":(convex(error,[weights]*len(old),uniform,False),uniform),
           "worst_origin_stack":(convex(error,[weights]*len(old),uniform,True),uniform),
           "phase_stack":(convex(error,[weights]*len(old),by_phase,False),by_phase)}
    output={};current=bank["n"+str(n)];scale=width(z[:,:n])
    for name,(combination,prior) in rules.items():
        pred=current@combination
        bias=weighted_median(np.concatenate([v@combination for v in error]),np.concatenate([w*weights for w in prior]))
        output[name]=pred;output[name+"_corrected"]=pred-.5*bias*scale
    return output


if __name__=="__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read()),allow_pickle=False) as x:
        out={"ids":x["ids"]}
        for n in (15,16,19):
            v=predict(x["early"],x["field"],x,n,float(x["period"]))
            out["n"+str(n)]=np.column_stack(list(v.values()));out["names"]=np.array(list(v))
    tmp=io.BytesIO();np.savez_compressed(tmp,**out);sys.stdout.buffer.write(tmp.getvalue())
