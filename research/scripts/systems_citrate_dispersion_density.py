"""Secondary study 1027 diagnostic on marginal distributions before allocation."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.special import gammaln,stdtr
from scripts import systems_citrate_dispersion as model
from scripts import systems_citrate_joint_test as old
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

NAMES=['constant','absolute','count','proportional','disagreement','equal','fitted']
ISSUE='bafee829969fe154319b0886edd39b552fb183010eb40c784c3e820a713fa390'
PLAN='e6c5e222516db4497c9d387dcdda7817cd06975a757692892e16091b5fb74a25'
PROTO='docs/systems_citrate_dispersion_density_plan.md'


def metrics(d,y,center,spread,weights):
    """Report each of five laws, their equal mixture and the issued mixture."""
    _,ix,count=np.unique(d,return_inverse=True,return_counts=True)
    df=(len(d)-count[ix]+4)[:,None,None]
    z=(y[:,None]-center)/spread
    logpdf=(gammaln((df+1)/2)-gammaln(df/2)-.5*np.log(np.pi*df)
            -np.log(spread)-.5*(df+1)*np.log1p(z*z/df))
    def combine(a):
        return np.concatenate([a,a.mean(1,keepdims=True),(a*weights[ix]).sum(1,keepdims=True)],1)
    prob=combine(stdtr(df,z))
    outside=combine(stdtr(df,-center/spread)+stdtr(df,(center-1)/spread))
    out=dict(log_density=np.log(combine(np.exp(logpdf))),outside=outside)
    for k in (50,80,95):
        tail=(100-k)/200.
        out['coverage'+str(k)]=((prob>=tail)&(prob<=1-tail)).astype(float)
    require(all(np.isfinite(v).all() for v in out.values()),'Invalid marginal')
    return out


def aggregate(d,raw):
    n=len(np.unique(d))
    W,freq=old.sampling.schedule(n)
    def report(z):
        intervals={str(k):old.intervals(z[n+1:n+1+k],None) for k in old.sampling.DRAWS}
        if len(freq):
            intervals['exact']=old.intervals(z[-len(freq):],freq)
        return dict(point=z[0],omissions=z[1:n+1].tolist(),intervals=intervals)
    summaries={}
    for k,a in raw.items():
        by_person=old.average(d,a)
        draws=W@by_person.mean(2)
        summaries[k]={name:dict(**report(z),channels=by_person[:,j].mean(0).tolist())
                      for j,(name,z) in enumerate(zip(NAMES,draws.T,strict=True))}
        if k=='log_density':
            best=NAMES[draws[0,:-1].argmax()]
            gains={name:report(draws[:,-1]-draws[:,j]) for j,name in enumerate(NAMES[:-1])}
            gains['best']=report(draws[:,-1]-draws[:,:-1].max(1))
    return dict(people=n,tumors=len(d),best=best,gains=gains,metrics=summaries)


def run(root):
    source=REPO/'scripts/systems_citrate_dispersion_density.py'
    require(__debug__ and digest(REPO/PROTO)==PLAN,'Unexpected diagnostic plan')
    signed=model.sets.record(root/'issued.json',ISSUE)
    earlier=model.sets.record(root.parent/model.sets.FOLDER/'issued.json',model.sets.PREV)
    panels={}
    for site in SITES:
        d,y,rows,_=model.sets.aligned(root,site,earlier['sites'][site])
        receipt=signed['sites'][site]
        with np.load(model.sets.checked(root/(site+'_pred.npz'),receipt['file'])) as f:
            np.testing.assert_array_equal(rows,f['rows'])
            m=y.sum(1)
            np.testing.assert_allclose(m,f['pred'][-1].sum(1),rtol=0.,atol=1.e-10)
            summary=metrics(d,y/m[:,None],f['centers'],f['spreads'],f['weights'])
        panels[site]=aggregate(d,summary)
    file=root/'density.json'
    with file.open('x') as out:
        json.dump(dict(study=1027,plan=PLAN,code=digest(source),issue=ISSUE,sites=panels),
                  out,indent=2,allow_nan=False)
    print(digest(file))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
