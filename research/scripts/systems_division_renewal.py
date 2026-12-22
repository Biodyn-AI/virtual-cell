"""Study 876, historical two-hour split likelihood under a renewal clock."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit, ndtri, softmax

BASE = Path("/Volumes/EXTERNAL_USB/Code/virtual-human-cell/analyses")
HOME = BASE / "2026-12-19-systems-division-renewal"
VECTORS = BASE / "2026-12-17-live-vectors"
LEDGER = "09ac532537865ec3841209b5a5bff4d097afc7be9c62325929fc253ef7fff4ae"
PLAN = "2e0ccf05e917fe96d9eb34b802e609c63b2033f1ad99df6a79774e71637d92df"
SITES = dict(Clemson20=(1600, 6), Granada=(209200, 275), Clemson10=(2790, 7))
MODES = ("no_age", "no_density", "pooled_time", "pooled_negative", "renewal")
NAMES = ("renewal_raw", "renewal_anchor", *("renewal_"+k for k in MODES[:-1]), "renewal")
FEATURES = [13,14,17,18,19,20,21,22,23,24,25,26,27,29]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, pin):
    require(not path.is_symlink() and digest(path)==pin, "Changed file "+str(path))
    return path


def manifest(path, pin):
    return {k:v for v,k in (s.split("  ",1) for s in checked(path,pin).read_text().splitlines())}


def previous(name):
    return checked(VECTORS/name, manifest(VECTORS/"SHA256SUMS", LEDGER)[name])


def load(path):
    with np.load(path,allow_pickle=False) as packet:
        return dict(packet)


def freeze(pin):
    require(__debug__, "Keep Python checks enabled")
    checked(Path("docs/repeat_systems_division_renewal_plan.md"), PLAN)
    for name,value in manifest(HOME/"frozen.sha256",pin).items():
        checked(HOME/name,value)
        if name.startswith("registration/"):
            folder = "tests" if "test_" in name else ("docs" if name.endswith(".md") else "scripts")
            checked(Path(folder)/Path(name).name,value)


def states(lag, rate, mode):
    require(rate in (2,4) and lag.dtype.kind=="i" and np.isin(lag,np.arange(-1,2*rate+1)).all(),
            "Invalid recorded lag")
    phases = 1 + (lag+rate//2-1)//(rate//2)
    return np.where(lag>0, 2 if mode=="pooled_time" else phases,
                    (lag<0) & (mode!="pooled_negative")).astype(int)


def transform(train, query):
    """Normal quantiles based only on previously completed observations."""
    def scores(x, ordered):
        midpoint = (np.searchsorted(ordered,x)+np.searchsorted(ordered,x,"right"))*.5
        return ndtri((midpoint+.5)/(len(ordered)+1)).clip(-4,4)
    z, q = np.empty(train.shape), np.empty(query.shape)
    for i, col in enumerate(train.T):
        ordered = np.sort(col)
        z[:,i], q[:,i] = scores(col,ordered), scores(query[:,i],ordered)
    return z,q


def priors(x,q,state,k,global_only,pooled_negative=False):
    """Shrink age and sister frequencies to a supported parent distribution."""
    masses = np.bincount(state,minlength=k)+.5
    if pooled_negative:
        masses[1] = 0.
    p = masses/masses.sum()
    if global_only:
        return np.broadcast_to(p,(len(q),k))
    def bands(a):
        return np.minimum(a[:,1]//4,8).astype(int) + 9*a[:,2].astype(int)
    age,query = bands(x),bands(q)
    def smooth(group, prior, size):
        counts = np.zeros((len(prior),k))
        np.add.at(counts,(group,state),1)
        return (counts+size*prior)/(counts.sum(axis=1,keepdims=True)+size)
    by_age = smooth(age,np.broadcast_to(p,(18,k)),128)
    both = smooth(2*age+x[:,6].astype(int),np.repeat(by_age,2,axis=0),64)
    return both[2*query+q[:,6].astype(int)]


def evidence(z,q,state,k):
    """Student log densities, dropping the common dimension-dependent factor."""
    moment = np.column_stack((np.ones(len(z)),z))
    base = (moment.T@moment)*(32./len(z))
    output = np.empty((len(q),k))
    for j in range(k):
        rows = moment[state==j]
        pooled = (rows.T@rows+base)/(len(rows)+32.)
        center = pooled[0,1:]
        scale = pooled[1:,1:]-np.outer(center,center)+.1*np.eye(len(center))
        delta = (q-center) @ np.linalg.inv(np.linalg.cholesky(scale)).T
        radius = np.einsum("ij,ij->i",delta,delta)
        output[:,j] = -.5*(np.linalg.slogdet(scale)[1]+(8+len(center))*np.log1p(radius/8))
    return output


def partition(x,start,stop):
    t = x[:,0]
    early,new = t+2<=start,(t>=start)&(t<stop)
    require(early.any() and new.any() and start in (24,36,48) and stop in (36,48,72),"Wrong forecast clock")
    return early,new


def forward(x,lag,rate,z):
    # Every row contains the offset and five sets of four auxiliary probabilities.
    out = np.zeros((len(x),1+4*len(MODES)))
    for start,stop in [(24,36),(36,48),(48,72)]:
        fit,test = partition(x,start,stop)
        require(not fit[len(lag):].any(), "Query entered training")
        target = lag[fit[:len(lag)]]
        a,b = x[fit],x[test]
        events = (target>0).sum()
        out[test,0] = (events*((z[test,3]+z[test,7])*.5)+16.*events/len(target))/(events+16.)
        tr,q = transform(a[:,FEATURES],b[:,FEATURES])
        full = evidence(tr,q,states(target,rate,"renewal"),6)
        for j,mode in enumerate(MODES):
            state = states(target,rate,mode)
            k = 3 if mode=="pooled_time" else 6
            likelihood = full
            if mode=="no_density":
                likelihood = np.zeros_like(full)
            elif mode.startswith("pooled_"):
                likelihood = evidence(tr,q,state,k)
            prior = priors(a,b,state,k,mode=="no_age",mode=="pooled_negative")
            joint = np.log(prior,where=prior>0,out=np.full_like(prior,-np.inf))+likelihood
            posterior = softmax(joint,axis=1)
            require(np.allclose(posterior.sum(1),1.),"Invalid posterior")
            event = posterior[:,2:].sum(1)
            out[test,1+4*j:5+4*j] = np.column_stack(
                (event, prior[:,2:].sum(1), posterior[:,2]/np.maximum(event,1e-300),posterior[:,1]))
    return out


def calibrate(x,offset,field,y):
    n = len(y)
    _,inv,counts = np.unique(field,return_inverse=True,return_counts=True)
    wt = (n/len(counts))/counts[inv]
    center = (wt/n)@x[:n]
    centered = x-center
    scale = np.sqrt((wt/n)@(centered[:n]**2)).clip(1.e-6)
    design = np.column_stack([np.ones(len(x)),(centered/scale).clip(-4.,4.)])
    a = design[:n]
    def objective(b):
        eta = offset[:n]+a@b
        return wt@(np.logaddexp(0.,eta)-y*eta)+32.*(b@b)
    b = np.zeros(a.shape[1])
    for step in range(50):
        p = expit(offset[:n]+a@b)
        g = a.T@(wt*(p-y))+64*b
        if np.max(abs(g)) < 1.e-6:
            break
        h = a.T@((wt*p*(1-p))[:,None]*a)+64*np.eye(len(b))
        direction = np.linalg.solve(h,g)
        value, fraction = objective(b),1.
        while objective(b-fraction*direction)>value+1.e-9:
            fraction *= .5
            require(fraction>1.e-10,"Line search")
        b -= fraction*direction
    else:
        raise ArithmeticError("Calibration did not converge")
    adjustment = np.clip(design[n:]@b,-np.log(4.),np.log(4.))
    return expit(offset[n:]+adjustment), dict(coef=b.tolist(),center=center.tolist(),sd=scale.tolist(),
                                             gradient=float(np.max(abs(g))))


def estimate(x,f,lag,rate,z):
    n = len(lag)
    t = x[:,0]
    require(x.shape==(len(f),30) and z.shape==(len(f),10) and np.isfinite(x).all()
            and np.isfinite(z).all() and (x[:,1]>=2).all() and np.isin(x[:,[2,6]],[0,1]).all()
            and np.isin(t[:n],np.arange(2,48,2)).all() and np.isin(t[n:],np.arange(48,72,2)).all()
            and np.array_equal(np.unique(t),np.arange(2,72,2)), "Invalid timing or schema")
    take = t>=24
    training = t[:n]>=24
    obs = lag[training]>0
    aux = forward(x,lag,rate,z)[take]
    def odds(p):
        return logit(p.clip(.00001,.99999))
    offset = odds(aux[:,0])
    anchor = [offset,odds(z[take,3])-odds(z[take,7])]
    rows = [aux[len(obs):,-4]]
    record = {}
    for j,name in enumerate(NAMES[1:]):
        terms = anchor.copy()
        if j:
            event,prior,early,missing = aux[:,4*j-3:4*j+1].T
            terms.extend([odds(event)-offset, odds(prior)])
            if name!="renewal_pooled_time":
                terms.append(early)
            if name!="renewal_pooled_negative":
                terms.append(missing)
        p,record[name] = calibrate(np.column_stack(terms),offset,f[:n][training],obs)
        rows.append(p)
    return np.column_stack(rows),record


def inputs(site):
    tag = "history_"+site
    files = json.loads(previous("inputs.json").read_text())["panels"][tag]["inputs"]
    forecasts = json.loads(previous("issued.json").read_text())["panels"][tag]["sources"]
    def read(prefix, name, pins):
        path = prefix+"/"+name+".npz"
        return load(checked(BASE/path,pins[path]))
    source = "2026-12-14-division-live-history/"+site
    pilot,query = (read(source,k,files) for k in ("pilot","query"))
    require(set(pilot)=={"x","field","key","lag"} and set(query)=={"x","field","key"},"Unexpected fields")
    x = pilot["x"]
    require(x[:,0].min()==2 and x[:,0].max()==46, "Pilot beyond cutoff")
    use = x[:,0]%2==0
    early = np.concatenate([np.flatnonzero(use&(x[:,0]>=s)&(x[:,0]<s+12)) for s in [24,36]])
    previous_fit = read("2026-12-17-division-recalibration",tag,forecasts)
    links = read("2026-12-17-division-recalibration-inputs",tag,forecasts)
    equal = np.testing.assert_array_equal
    equal(links["index"],early)
    equal(links["key"],pilot["key"][early])
    equal(links["times"].mean(0),previous_fit["forward"][:,7])
    equal(links["tree"],previous_fit["forward"][:,8])
    equal(previous_fit["training_field"],pilot["field"][early])
    equal(previous_fit["training_hour"],x[early,0])
    equal(previous_fit["y"],pilot["lag"][early]>0)
    z = np.zeros((len(x),10))
    z[early] = previous_fit["forward"]
    phase = read("2026-12-17-division-phase",tag,forecasts)
    for item in (previous_fit,phase):
        equal(item["field"],query["field"])
        equal(item["key"],query["key"])
        equal(item["hour"],query["x"][:,0])
    equal((len(query["field"]),len(np.unique(query["field"]))),SITES[site])
    current = previous_fit["query"]
    equal(current[:,3],phase["depth"])
    equal(current[:,7],phase["timing"])
    y = pilot["lag"][use]
    m = (y>0).sum()
    equal((m*((current[:,3]+current[:,7])*.5)+16.*(m/len(y)))/(m+16.),
          phase["prob"][:,phase["names"].tolist().index("phase_anchor")])
    return np.vstack([x[use],query["x"]]),np.r_[pilot["field"][use],query["field"]],y,\
        np.vstack([z[use],current]),query["key"]


def issue(pin):
    freeze(pin)
    folder=HOME/"issued"
    folder.mkdir()
    details={}
    for site in SITES:
        x,f,lag,z,key = inputs(site)
        pred, diagnostics = estimate(x,f,lag,2 if site=="Granada" else 4,z)
        require(np.isfinite(pred).all() and pred.min()>=0 and pred.max()<=1, "Invalid prediction")
        path = folder/(site+".npz")
        np.savez_compressed(path,key=key,field=f[len(lag):],hour=x[len(lag):,0],pred=pred,names=NAMES)
        details[site] = dict(file=digest(path),pilot=len(lag),events=int((lag>0).sum()),
                             fitted=diagnostics,query=len(pred))
        print("Issued",site,digest(path),flush=True)
        del x,f,lag,z,key,pred
    freeze(pin)
    receipt = folder/"issued.json"
    with receipt.open("x") as stream:
        print(json.dumps(dict(study=876,plan=PLAN,lock=pin,source=LEDGER,sites=details),
                         indent=2,allow_nan=False),file=stream)
    print("Release",digest(receipt),flush=True)


if __name__=="__main__":
    issue(*sys.argv[1:])
