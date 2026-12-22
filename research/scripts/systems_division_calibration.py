"""896. Calibrate split timing and high risks with strictly forward pilot forecasts."""
import json
from pathlib import Path
import resource
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import logit,softmax
import torch
from scripts import systems_division_events as e
from scripts import systems_division_renewal as b
from scripts import systems_division_trajectories as prev

HOME=b.BASE/"2026-12-19-systems-division-calibration"
PRIOR="9172c9011004765293100bb864b4eca0baa7a0af20d2c9cc5508d48fdef0f99d"
NAMES=("cal_scale","cal_binary","cal_no_high","cal_no_timing","cal_no_hazard","cal_no_tree",
       "cal_shuffle","cal_time")
require=b.require


def freeze(pin):
    require(__debug__,"Use Python checks")
    for rel,sha in b.manifest(HOME/"frozen.sha256",pin).items():
        stored=b.checked(HOME/rel,sha)
        folder="tests" if stored.name.startswith("test_") else ("docs" if stored.suffix==".md" else "scripts")
        b.checked(Path(folder)/stored.name,sha)
    b.checked(e.HOME/"SHA256SUMS",PRIOR)
    b.checked(prev.PROJECTION,prev.PROJECT)


def previous(name):
    pin=b.manifest(e.HOME/"SHA256SUMS",PRIOR)[name]
    return b.checked(e.HOME/name,pin)


def blocks(hour,y,cutoff):
    """Late pilot outcomes are individually censored, including unresolved intervals."""
    require(cutoff in (24,36,48) and hour[:len(y)].max()<=46,"Wrong boundary")
    fit=np.flatnonzero(hour+2<=cutoff)
    test=np.flatnonzero((hour>=cutoff)&(hour<(72 if cutoff==48 else cutoff+12)))
    require(len(fit) and len(test) and fit.max()<len(y),"Invalid temporal partition")
    end=hour[fit,None]+2*np.arange(1,5)[None,:]
    status=np.where(end<=cutoff,y[fit],-1)
    require((status[:,0]>=0).all() and (end[status>=0]<=cutoff).all(),"Pilot censoring")
    return fit,test,status


def forward(x,field,y,track):
    heads=np.zeros((len(x),6))
    weight=np.zeros(len(x))
    rate=np.zeros(len(x))
    reports=[]
    for cutoff in (24,36,48):
        fit,test,target=blocks(x[:,0],y,cutoff)
        rows=np.r_[fit,test]
        n=len(fit)
        inputs=e.features(x[rows],field[rows],track[rows],n)
        lead=e.projection(x[rows])
        steps=min(1152,max(192,int(np.ceil(4*n/1024))))
        heads[test]=np.mean([e.train(inputs,lead,target,seed,steps) for seed in (89001,89002)],axis=0)
        events=int((target[:,0]>=2).sum())
        weight[test]=events/(events+16)
        rate[test]=events/n
        reports.append(dict(cutoff=cutoff,fit=n,forecast=len(test),events=events,
            windows=(target>=0).sum(0).tolist(),train_max=float(x[fit,0].max())))
        print("Forward",reports[-1],flush=True)
    np.testing.assert_allclose(heads[x[:,0]>=24].sum(1),1.,atol=1.e-6)
    return heads,weight,rate,reports


def design(h,z,w,rate,mode):
    """The anchor allocates mass. The network supplies the within-class shape."""
    require(mode in NAMES,"Unknown calibration")
    def odds(p):
        return logit(np.clip(p,1.e-5,1-1.e-5))
    raw=z[:,7] if mode=="cal_no_tree" else .5*(z[:,3]+z[:,7])
    anchor=np.clip(w*raw+(1-w)*rate,1.e-5,1-1.e-5)
    risk=odds(anchor)
    base=[risk]
    if mode!="cal_scale":
        columns=[5,6,7] if mode=="cal_no_tree" else [2,3,4,5,6,7,8]
        base.extend([odds(z[:,0]),odds(z[:,1])-odds(z[:,0]),odds(z[:,columns])-risk[:,None]])
    timing=np.full((len(h),4),.25)
    stop=np.full(len(h),.5)
    evidence=[]
    if mode not in ("cal_no_hazard","cal_scale"):
        mass=h[:,2:].sum(1)
        stop=h[:,1]/h[:,:2].sum(1)
        evidence.extend([odds(mass)-risk,odds(stop)])
        if mode!="cal_no_timing":
            timing=h[:,2:]/mass[:,None]
            evidence.extend([odds(timing[:,0]),odds(timing[:,:2].sum(1))])
    base.extend(evidence)
    if mode not in ("cal_no_high","cal_scale"):
        base.append(np.maximum(0.,risk-logit(.1)))
        base.extend((anchor/(anchor+.1))*col for col in evidence)
    if mode in ("cal_binary","cal_scale"):
        prior=np.c_[1-anchor,anchor]
    else:
        prior=np.c_[(1-anchor)*(1-stop),(1-anchor)*stop,anchor[:,None]*timing]
    np.testing.assert_allclose(prior.sum(1),1.,atol=1.e-12)
    require(np.isfinite(prior).all() and prior.min()>0,"Invalid offset")
    return np.column_stack(base),np.log(prior)


def calibrate(x,offset,field,y):
    n=len(y)
    _,inv,counts=np.unique(field[:n],return_inverse=True,return_counts=True)
    wt=n/len(counts)/counts[inv]
    center=(wt/n)@x[:n]
    scale=np.sqrt((wt/n)@((x[:n]-center)**2)).clip(1.e-6)
    features=np.c_[np.ones(len(x)),np.clip((x-center)/scale,-4,4)]
    train=features[:n]
    nclass=offset.shape[1]
    truth=(y>=2).astype(int) if nclass==2 else y
    nextrow=np.arange(n)
    def objective(flat):
        coeff=flat.reshape(train.shape[1],nclass)
        score=offset[:n]+train@coeff
        score-=score.max(1,keepdims=True)
        probabilities=np.exp(score)
        denominator=probabilities.sum(1)
        loss=wt@(np.log(denominator)-score[nextrow,truth])+32.*(flat@flat)
        probabilities/=denominator[:,None]
        probabilities[nextrow,truth]-=1
        gradient=train.T@(probabilities*wt[:,None])+64.*coeff
        return float(loss),gradient.ravel()
    answer=minimize(objective,np.zeros(train.shape[1]*nclass),jac=True,method="L-BFGS-B",
                    options=dict(maxiter=500,ftol=1.e-14,gtol=1.e-6))
    grad=float(np.abs(answer.jac).max())
    require(answer.success and grad<.005,"Calibration convergence")
    coeff=answer.x.reshape(train.shape[1],nclass)
    prediction=softmax(offset[n:]+np.clip(features[n:]@coeff,-np.log(4),np.log(4)),axis=1)
    record=dict(coef=coeff.tolist(),center=center.tolist(),scale=scale.tolist(),
                gradient=grad,iterations=int(answer.nit))
    return prediction[:,1 if nclass==2 else 2:].sum(1),record


def fit(site):
    x,f,key,y,track,_=e.inputs(site)
    n=len(y)
    heads,w,rate,report=forward(x,f,y,track)
    del track
    expected=b.load(previous(f"issued/{site}.npz"))
    for name,value in [("hour",x[n:,0]),("field",f[n:]),("key",key[n:])]:
        np.testing.assert_array_equal(expected[name],value)
    np.testing.assert_allclose(heads[n:],expected["heads"][0],rtol=0,atol=1.e-9)
    original,fields,lag,z,query=b.inputs(site)
    for left,right in [(x,original),(f,fields),(key[n:],query),
                       (b.states(lag,2 if site=="Granada" else 4,"renewal"),y[:,0])]:
        np.testing.assert_array_equal(left,right)
    del original,fields,expected
    use=x[:,0]>=24
    labels=y[use[:n],0]
    h,bank,weight,prior,unit,hour=(v[use] for v in (heads,z,w,rate,f,x[:,0]))
    require((hour[:len(labels)]+2<=48).all() and (hour[len(labels):]>=48).all(),"Calibration split")
    require(np.isfinite(bank).all() and bank.min()>=0 and bank.max()<=1,"Earlier forecasts")
    estimates,records=[],{}
    for mode in NAMES:
        hazard=h[prev.exchange(unit,hour)] if mode=="cal_shuffle" else h
        matrix,offset=design(hazard,bank,weight,prior,mode)
        pred,records[mode]=calibrate(matrix,offset,unit,labels)
        estimates.append(pred)
        del matrix,offset
    p=np.column_stack(estimates)
    require(np.isfinite(p).all() and p.min()>=0 and p.max()<=1,"Invalid probability")
    return (dict(key=key[n:],field=f[n:],hour=x[n:,0],birth=x[n:,2],pred=p,names=NAMES),
            dict(key=key[use],field=unit,hour=hour,calibration=labels,heads=h,
                 bank=bank,weight=weight,prior=prior),report,records)


def issue(pin):
    freeze(pin)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    folder=HOME/"issued"
    folder.mkdir()
    details={}
    for site in b.SITES:
        print("Reconstruct pilot",site,flush=True)
        query,pilot,report,records=fit(site)
        file=folder/(site+".npz")
        audit=folder/(site+"_forward.npz")
        np.savez(file,**query)
        np.savez(audit,**pilot)
        labels=pilot["calibration"]
        details[site]=dict(file=b.digest(file),forward=b.digest(audit),fits=records,
            cutoffs=report,calibration=len(labels),events=int((labels>=2).sum()),query=len(query["key"]),
            peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        print("Issued",site,details[site]["file"],details[site]["peak_bytes"],flush=True)
        del query,pilot
    freeze(pin)
    receipt=folder/"issued.json"
    with receipt.open("x") as stream:
        print(json.dumps(dict(study=896,lock=pin,source=PRIOR,sites=details),indent=2),file=stream)
    print("Release",b.digest(receipt),flush=True)


if __name__=="__main__":
    issue(*sys.argv[1:])
