"""1029. Proper marginal scores for bounded laws and the previous Student models."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import stdtr,gammaln
from scipy.integrate import quad_vec
from scripts import systems_citrate_simplex as m
from scripts import systems_citrate_joint_test as old
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

PREVIOUS='bafee829969fe154319b0886edd39b552fb183010eb40c784c3e820a713fa390'
METHODS=['1027/'+k for k in ('constant','absolute','count','proportional','disagreement','equal','fitted')]+m.NAMES
METRICS=('crps','coverage50','coverage80','coverage95')


def empirical(x,w,y):
    # Half of the pairwise term is a single sum after sorting each coordinate.
    order=np.argsort(x,axis=0)
    z=np.sort(x,axis=0)
    v=w[order]
    cdf=np.cumsum(v,axis=0)
    gap=(z*v*(2*cdf-v-1.)).sum(0)
    scores=[w@abs(x-y)-gap]
    for k in (.5,.8,.95):
        lo,hi=[z[np.minimum((cdf<a).sum(0),len(x)-1),np.arange(len(y))]
               for a in ((1.-k)/2.,(1.+k)/2.)]
        scores.append((lo<=y)&(y<=hi))
    return np.stack(scores)


def student(df,y,mu,sd,w):
    """Use exact E|X−y| for a Student variable and integrate F(1−F) for each law."""
    def mix(x):
        return np.vstack([x,x.mean(0),(x*w).sum(0)])
    z=(y-mu)/sd
    pdf=np.exp(gammaln((df+1)/2.)-gammaln(df/2.)-.5*np.log(df*np.pi)-.5*(df+1)*np.log1p(z*z/df))
    mean_abs=mix(sd*(z*(2*stdtr(df,z)-1.)+2*(df+z*z)*pdf/(df-1.)))
    def integrand(t):
        p=mix(stdtr(df,(t-mu)/sd))
        return p*(1.-p)
    correction,error=quad_vec(integrand,-np.inf,np.inf,epsabs=1.e-10,epsrel=1.e-10)
    require(error<1.e-8,'Imprecise Student scoring')
    distance=np.abs(2*mix(stdtr(df,z))-1.)
    return np.stack([mean_abs-correction,*[distance<=k for k in (.50,.80,.95)]])


def summarize(d,raw):
    n=len(np.unique(d))
    W,freq=old.sampling.schedule(n)
    def report(z):
        intervals={str(k):old.intervals(z[n+1:n+1+k],None) for k in old.sampling.DRAWS}
        if len(freq):
            intervals['exact']=old.intervals(z[-len(freq):],freq)
        return dict(point=z[0],omissions=z[1:n+1].tolist(),intervals=intervals)
    summaries={}
    for i,name in enumerate(METRICS):
        per=old.average(d,raw[:,i])
        draws=W@per.mean(-1)
        summaries[name]={method:dict(**report(draws[:,j]),channels=per[:,j].mean(0).tolist())
                         for j,method in enumerate(METHODS)}
        if i==0:
            contrasts={key:report(draws[:,k]-draws[:,-1]) for k,key in enumerate(METHODS[:-1])}
            for key,idx in [('all',slice(0,14)),('previous',slice(0,7)),('controls',slice(7,14))]:
                best=draws[:,idx].min(1)
                leader=METHODS[idx][draws[0,idx].argmin()]
                contrasts[key]=dict(**report(best-draws[:,-1]),winner=leader)
    return dict(people=n,tumors=len(d),metrics=summaries,gains=contrasts)


def run(root,pin):
    issue=m.sets.record(root/'issued.json',pin)
    require(__debug__ and issue['plan']==m.PLAN and issue['methods']==m.NAMES
            and issue['code']=={k:digest(REPO/k) for k in m.CODE},'Wrong program')
    earlier=m.sets.record(root.parent/m.sets.FOLDER/'issued.json',m.sets.PREV)
    base=root.parent/'2026-12-19-systems-citrate-dispersion'
    last=m.sets.record(base/'issued.json',PREVIOUS)
    panels={}
    for site in SITES:
        d,y,rows,_=m.sets.aligned(root,site,earlier['sites'][site])
        y/=y.sum(1,keepdims=True)
        _,ix,count=np.unique(d,return_inverse=True,return_counts=True)
        def load(home,source,keys):
            info=source['sites'][site]
            with np.load(m.sets.checked(home/(site+'_pred.npz'),info['file'])) as f:
                np.testing.assert_array_equal(rows,f['rows'])
                return [f[k] for k in keys]
        mu,sd,w=load(base,last,['centers','spreads','weights'])
        s,v=load(root,issue,['samples','weights'])
        raw=np.zeros((len(d),4,15,6))
        for i in range(len(d)):
            raw[i,:,:7]=student(len(d)-count[ix[i]]+4,y[i],mu[i],sd[i],w[ix[i]])
            active=d!=d[i]
            for j in range(8):
                raw[i,:,7+j]=empirical(s[j,i,active],v[j,i,active],y[i])
        require(np.isfinite(raw).all() and raw.min()>=-1.e-12,'Invalid score')
        panels[site]=summarize(d,raw)
        print(site,flush=True)
    file=root/'proper.json'
    with file.open('x') as out:
        json.dump(dict(study=1029,issue=pin,prior=PREVIOUS,plan=m.PLAN,sites=panels),
                  out,indent=2,allow_nan=False)
    print(digest(file))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2])
