"""907. Forecast split risks under uncertain, persistent recording-level incidence."""
import json
from pathlib import Path
import resource
import sys
import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import softmax
from scripts import systems_division_renewal as b
from scripts import systems_division_trajectories as geometry

HOME=b.BASE/"2026-12-19-systems-division-incidence"
PARENT=b.BASE/"2026-12-19-systems-division-calibration"
PRIOR="9c58dda934f824c93fe5a9daf710958b3ec67e682b316caf0ac1811e90ba0272"
NAMES=("inc_raw","inc_direct","inc_reset","inc_lag","inc_symmetric","inc_level","inc_recent","incidence")
require=b.require


def freeze(pin):
    require(__debug__,"Use Python checks")
    for rel,sha in b.manifest(HOME/"frozen.sha256",pin).items():
        stored=b.checked(HOME/rel,sha)
        folder="tests" if stored.name.startswith("test_") else ("docs" if stored.suffix==".md" else "scripts")
        b.checked(Path(folder)/stored.name,sha)
    b.checked(PARENT/"SHA256SUMS",PRIOR)


def previous(name):
    return b.checked(PARENT/name,b.manifest(PARENT/"SHA256SUMS",PRIOR)[name])


def grid():
    z=np.arange(-2,2.1,.5)
    transition=softmax(-.5*((z[None,:]-.8*z[:,None])/.45)**2,axis=1)
    system=transition.T-np.eye(len(z))
    system[-1]=1.
    pi=np.linalg.solve(system,np.eye(len(z))[-1])
    require(pi.min()>0 and abs(pi@transition-pi).max()<1.e-13,"Unstable chain")
    return pi,transition,np.exp(z)/(pi@np.exp(z))


def windows(x,field):
    """Treat an absent clock as missing, never as a zero split count with exposure."""
    key=np.c_[field,x[:,0]]
    clocks,first,group=np.unique(key,axis=0,return_index=True,return_inverse=True)
    require(np.array_equal(x[:,9:11],x[first[group],9:11]),"Inconsistent image")
    possible=clocks[:,1]>=24
    shifts=clocks[possible]
    inv=group[x[:,0]>=24]
    ix={tuple(pair):j for j,pair in enumerate(clocks)}
    index=np.array([[ix.get((unit,hour-gap),-1) for gap in (18,12,6,0)] for unit,hour in shifts])
    cells=np.where(index>=0,np.rint(np.exp(x[first[index],9].astype(float))),0.)
    observed=6*cells*x[first[index],10]
    require((cells[:,-1]>0).all() and (observed>=0).all(),"Invalid rate")
    return shifts,np.cumsum(possible)[inv]-1,cells,observed


def forecast(count,exposure):
    """Condition the hidden state on disjoint windows and propagate to the next."""
    require(count.shape==exposure.shape and count.ndim==2 and (count>=0).all() and
            (exposure>=0).all() and np.all(count[exposure==0]==0),"Invalid event window")
    pi,transition,intensity=grid()
    state=np.broadcast_to(pi,(len(count),len(pi)))
    for n,r in zip(count.T,exposure.T,strict=True):
        log_weights=np.log(state)+np.outer(n,np.log(intensity))-np.outer(r,intensity)
        state=softmax(log_weights,axis=1)@transition
    return state


def hazards(p):
    """Find nine conditional probabilities with the requested marginal risk."""
    require(p.ndim==1 and np.all((0<=p)&(p<=1)),"Probability domain")
    pi,_,intensity=grid()
    lo=np.zeros(len(p))
    hi=-np.log1p(-np.minimum(p,1.-1.e-16))/intensity.min()
    for _ in range(52):
        mid=(lo+hi)*.5
        below=-np.expm1(-np.outer(mid,intensity))@pi<p
        lo=np.where(below,mid,lo)
        hi=np.where(below,hi,mid)
    out=-np.expm1(-np.outer(hi,intensity))
    out[p==1]=1.
    require(abs(out@pi-p).max()<1.e-12,"Incorrect hazard")
    return out


def design(p,change,mode):
    strength=p/(p+.10)
    level=mode=="inc_level"
    parts=np.ones((len(p),1)) if level else np.c_[1-strength,strength]
    target=[.375] if level else [.5,.25]
    effect=parts*change[:,None]
    if mode=="inc_symmetric":
        return effect,np.array(target)
    return np.c_[effect.clip(min=0),effect.clip(max=0)],np.array(target*2)


def transfer(x,target,field,error):
    """Bounded response to a risk change, leaving the anchor fixed at zero change."""
    require(len(x)==len(field)==len(error),"Fit must contain pilots only")
    _,inv,counts=np.unique(field,return_inverse=True,return_counts=True)
    weight=np.sqrt(len(field)/(len(counts)*counts[inv]))
    design=np.vstack([x*weight[:,None],2*np.eye(len(target))])
    response=np.r_[error*weight,2*target]
    fit=lsq_linear(design,response,bounds=(0,1),method="bvls",tol=1.e-12)
    require(fit.success and fit.optimality<1.e-8,"Fit not stationary")
    return fit.x


def assign(values,ordering,field,hour):
    low=np.lexsort((values,hour,field))
    high=np.lexsort((ordering,hour,field))
    output=np.empty_like(values)
    output[high]=values[low]
    return output


def context(site):
    """Join verified pilot labels to issued estimates, with no evaluation labels."""
    x,f,lag,z,key=b.inputs(site)
    history=b.load(previous(f"issued/{site}_forward.npz"))
    use=x[:,0]>=24
    y=lag[use[:len(lag)]]>0
    n=len(y)
    hour=x[use,0]
    equal=np.testing.assert_equal
    for k,j in [("hour",hour),("field",f[use]),("bank",z[use])]:
        equal(history[k],j)
    equal(history["calibration"]>=2,y)
    equal(history["key"][n:],key)
    require(hour[:n].max()+2<=48 and hour[n:].min()==48,"Pilot split")
    w,rate=history["weight"],history["prior"]
    for cutoff,stop in [(24,36),(36,48),(48,72)]:
        earlier=lag[x[:len(lag),0]+2<=cutoff]>0
        mask=(hour>=cutoff)&(hour<stop)
        require(earlier.sum()>0 and np.all(w[mask]==earlier.sum()/(earlier.sum()+16))
                and np.all(rate[mask]==earlier.mean()),"Pilot exposure mismatch")
    bank=z[use]
    anchor=w*.5*(bank[:,3]+bank[:,7])+(1.-w)*rate
    require(bank[:,0].min()>0 and bank[:,1].min()>0,"Positive baseline needed")
    folder,pin=geometry.SOURCES["rank_legacy"]
    path=b.BASE/("2026-12-17-"+folder)
    item="history_"+site+".npz"
    with np.load(b.checked(path/item,b.manifest(path/"SHA256SUMS",pin)[item])) as q:
        for k,r in [("key",key),("hour",hour[n:]),("field",f[len(lag):])]:
            equal(q[k],r)
        ranking=q["prob"][:,q["names"].tolist().index("rank_legacy")]
    check=assign(anchor[n:],ranking,f[len(lag):],hour[n:])
    np.testing.assert_allclose(check,ranking,rtol=0,atol=1.e-12)
    return x,f,key,y,bank[:,:2],anchor,ranking


def fit(site):
    x,f,key,y,rates,p,rank=context(site)
    clocks,group,cells,events=windows(x,f)
    n=len(y)
    field=f[x[:,0]>=24]
    hour=x[x[:,0]>=24,0]
    _,first=np.unique(group,return_index=True)
    np.testing.assert_array_equal(rates[first[group]],rates)
    exposure=3*cells*rates[first,:1]
    full=forecast(events,exposure)
    posteriors={"inc_reset":forecast(events[:,3:],exposure[:,3:]),
                "inc_lag":forecast(events*np.array([1,1,1,0]),exposure*np.array([1,1,1,0]))}
    conditional=hazards(p)
    raw=np.einsum("ij,ij->i",conditional,full[group])
    estimates,coefficients=[],{}
    for mode in NAMES:
        change=raw-p
        if mode in posteriors:
            change=np.einsum("ij,ij->i",conditional,posteriors[mode][group])-p
        if mode=="inc_recent":
            change=1.-(1.-p)**(rates[:,1]/rates[:,0])-p
        if mode=="inc_direct":
            adjusted=raw[n:]
        else:
            features,target=design(p,change,mode)
            beta=transfer(features[:n],target,field[:n],y-p[:n])
            coefficients[mode]=beta.tolist()
            adjusted=p[n:]+features[n:]@beta
        if mode!="inc_raw":
            adjusted=assign(adjusted,rank,field[n:],hour[n:])
        estimates.append(adjusted)
    output=np.column_stack(estimates)
    require(np.isfinite(output).all() and output.min()>=0 and output.max()<=1,"Probability range")
    packet=dict(key=key,field=field[n:],hour=hour[n:],birth=x[len(x)-len(key):,2],
                pred=output,names=NAMES,clocks=clocks,posterior=full)
    details=dict(fit=n,events=int(y.sum()),query=len(key),images=len(clocks),
                 missing=int((cells==0).sum()),coefficients=coefficients)
    return packet,details


def issue(pin):
    freeze(pin)
    folder=HOME/"issued"
    folder.mkdir()
    details={}
    for site in b.SITES:
        packet,record=fit(site)
        file=folder/(site+".npz")
        with file.open("xb") as out:
            np.savez(out,**packet)
        details[site]=dict(file=b.digest(file),peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                           **record)
        print(site,details[site],flush=True)
    freeze(pin)
    receipt=folder/"issued.json"
    with receipt.open("x") as stream:
        print(json.dumps(dict(study=907,lock=pin,source=PRIOR,sites=details),indent=2,
                         allow_nan=False),file=stream)
    print("Release",b.digest(receipt),flush=True)


if __name__=="__main__":
    issue(*sys.argv[1:])
