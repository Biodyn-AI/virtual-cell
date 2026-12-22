"""Estimate cumulative mitosis and G2-exit probabilities by propagating observed event hazards."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.linalg import solve_triangular
from scipy.special import expit, softmax

from daughter_fates import HORIZONS, TEST_HOURS, evaluate, joint, prepare
from daughter_reporter_history import design, eligible
from daughter_reporter_source import ARMS, SOURCE_SHA
from lineage_clock import load, save
from rb_independent_division import digest
from rb_inheritance_transfer import equal_weights
from rb_lineage_division import coefficients

NEW_CLOCKS=(5,11,17)
INPUTS=("age","velocity","paired_velocity","lagged_phase_velocity")


def softmax_fit(x,labels,weight,classes):
    nfeatures=x.shape[1]
    target=np.eye(classes)[labels]
    # Whiten only the optimizer coordinates. The original ridge penalty and
    # unpenalized intercept are preserved, including for correlated splines.
    ridge=np.diag(np.r_[0.,np.ones(nfeatures-1)])
    chol=np.linalg.cholesky(x.T@(weight[:,None]*x)+ridge)
    transform=solve_triangular(chol.T,np.eye(nfeatures),lower=False)
    design_scaled=x@transform
    penalty=transform.T@ridge@transform
    def objective(flat):
        theta=flat.reshape(nfeatures,classes-1)
        logits=np.column_stack([np.zeros(len(x)),design_scaled@theta])
        logits-=logits.max(axis=1,keepdims=True)
        exponent=np.exp(logits)
        total=exponent.sum(axis=1)
        regularizer=penalty@theta
        loss=weight@(np.log(total)-logits[np.arange(len(x)),labels])+.5*np.sum(theta*regularizer)
        grad=design_scaled.T@(weight[:,None]*(exponent/total[:,None]-target)[:,1:])+regularizer
        return loss,grad.ravel()
    result=minimize(objective,np.zeros(nfeatures*(classes-1)),jac=True,method="L-BFGS-B",
                    options={"maxiter":500,"ftol":1e-10})
    if not result.success: raise ValueError(result.message)
    return (transform@result.x.reshape(nfeatures,classes-1)).tolist()


def predict_softmax(x,parameters):
    return softmax(np.column_stack([np.zeros(len(x)),x@parameters]),axis=1)


def accumulate(hazards,missing):
    rows,periods=missing.shape
    predicted=np.empty((rows,periods,4))
    remaining=np.ones(rows)
    divisions=np.zeros(rows)
    exits=np.zeros(rows)
    for j in range(periods):
        divisions+=remaining*hazards[:,j,1]
        exits+=remaining*hazards[:,j,2]
        remaining*=hazards[:,j,0]
        predicted[:,j,0]=remaining*(1-missing[:,j])
        predicted[:,j,1]=divisions
        predicted[:,j,2]=exits
        predicted[:,j,3]=remaining*missing[:,j]
    return predicted


def fit(donor,mode):
    both=len({r["active"] for r in donor})>1
    x=design(donor,mode,True,both)
    weight=equal_weights(donor)
    obs=np.array([r["fates"] for r in donor])
    predictions=[]
    prior_event=np.zeros(len(donor),bool)
    for j in range(len(HORIZONS)):
        y=obs[:,j]
        event=(y==1)|(y==2)
        if np.any(prior_event&~event):
            raise ValueError("A documented division or exit cannot be reversed")
        # Unresolved follow-up is a separate observation process. A later
        # confirmed event remains eligible even after a missing earlier image.
        risk=~prior_event
        classes=np.where(event,y,0)
        predictions.append({"direct":softmax_fit(x,y,weight,4),
                            "event_hazard":softmax_fit(x[risk],classes[risk],weight[risk],3),
                            "missing":coefficients(x[~event],(y[~event]==3).astype(float),weight[~event],False)})
        prior_event=event
    return {"both":both,"periods":predictions}


def predict(rows,mode,fitted):
    x=design(rows,mode,True,fitted["both"])
    periods=fitted["periods"]
    direct=np.stack([predict_softmax(x,f["direct"]) for f in periods],axis=1)
    hazard=np.stack([predict_softmax(x,f["event_hazard"]) for f in periods],axis=1)
    missing=np.column_stack([expit(x@f["missing"]) for f in periods])
    return direct,accumulate(hazard,missing)


def freeze(donors):
    return {arm:{mode:fit([r for name,rs in donors.items() if name!=arm for r in rs],mode)
                 for mode in INPUTS} for arm in ARMS}


def score(workbook,models,donors):
    groups=prepare(workbook,TEST_HOURS+NEW_CLOCKS)
    output={}
    for arm,group in groups.items():
        rows=eligible(group,True)
        hour=np.array([r["hour"] for r in rows])
        donor=[r for name,rs in donors.items() if name!=arm for r in rs]
        p={}
        for mode in INPUTS:
            p["direct_"+mode],p["hazard_"+mode]=predict(rows,mode,models[arm][mode])
            p["neighbors_"+mode]=joint(donor,rows,mode)
        output[arm]={}
        for key,clocks in (("new",NEW_CLOCKS),("previous",TEST_HOURS)):
            ix=np.isin(hour,clocks)
            target=[r for r,i in zip(rows,ix) if i]
            methods={}
            for name,forecast in p.items():
                q=forecast[ix]
                methods[name]={"horizons":evaluate(target,q,clocks),
                               "nonmonotone_division":int(np.any(np.diff(q[:,:,1],axis=1)<-1e-10,axis=1).sum()),
                               "nonmonotone_exit":int(np.any(np.diff(q[:,:,2],axis=1)<-1e-10,axis=1).sum())}
            output[arm][key]={"landmarks":len(target),"methods":methods}
    return output


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);subs=cli.add_subparsers(dest="stage",required=True)
    for name,args in (("freeze",("donors","output")),("score",("workbook","donors","models","output"))):
        cmd=subs.add_parser(name)
        for arg in args:cmd.add_argument(arg,type=Path)
        if name=="score":cmd.add_argument("--sha256",required=True)
    a=cli.parse_args()
    source=load(a.donors)
    if source["source_sha256"]!=SOURCE_SHA:cli.error("Unexpected training source")
    if a.stage=="freeze":
        out={"donor_sha256":digest(a.donors),"fits":freeze(source["donors"])}
    else:
        if digest(a.models)!=a.sha256:cli.error("Incorrect frozen models")
        fitted=load(a.models)
        if fitted["donor_sha256"]!=digest(a.donors):cli.error("Training donors differ")
        out={"arms":score(a.workbook,fitted["fits"],source["donors"]),"fits_sha256":a.sha256}
    save(a.output,out)
