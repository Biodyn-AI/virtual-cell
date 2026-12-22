"""922. Timed split hazards with Efron competition and partial pilot pooling."""
import json
from pathlib import Path
import resource
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from scripts import systems_division_incidence as prev
from scripts import systems_division_renewal as b

HOME = b.BASE/'2026-12-19-systems-division-history'
PRIOR = '0e556cf2dd5393e13debaf91bc3bf385319a514a55e1f363f8082e86ed18df26'
PLAN = '7f423058e1805c03e662c95789fefd92b2f2e8edb4b4d47785051b17165e7680'
PAIRS = [('Clemson20','Granada'),('Clemson10','Granada')]
MODES = ('hist_local','hist_shared','hist_marginal','hist_race','hist_binary','hist_resolved',
         'hist_no_loss','history_hazard')
NAMES = (*MODES[:-1],'hist_order','hist_scale',MODES[-1])
require = b.require


def verified(name):
    pin = b.manifest(prev.HOME/'SHA256SUMS',PRIOR)[name]
    return b.checked(prev.HOME/name,pin)


def freeze(pin):
    require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_history_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    prev.freeze(b.digest(verified('frozen.sha256')))


def save(path, record):
    with path.open('x') as out:
        print(json.dumps(record,allow_nan=False),file=out)
    return b.digest(path)


def context(site):
    """Reuse the 907 time guard, then verify every six-way pilot target."""
    x,f,key,y,_,anchor,_ = prev.context(site)
    history = b.load(prev.previous(f'issued/{site}_forward.npz'))
    use = x[:,0]>=24
    lag = b.inputs(site)[2]
    labels = b.states(lag[use[:len(lag)]],2 if site=='Granada' else 4,'renewal')
    equal = np.testing.assert_array_equal
    equal(history['calibration'],labels)
    equal(history['key'][len(y):],key)
    equal(history['field'],f[use])
    equal(history['hour'],x[use,0])
    equal(labels>=2,y)
    return dict(history,x=x[use],p=anchor)


def prepare(packet,mode):
    n = len(packet['calibration'])
    hour = packet['hour']
    require(n>0 and hour[:n].min()>=24 and hour[:n].max()+2<=48 and hour[n:].min()>=48
            and hour[n:].max()<=70 and not np.any(hour%2),'Forward boundary')
    require(mode in MODES,'Unknown correction')
    x,p = packet['x'].astype(float),packet['p']
    heads,bank = packet['heads'].astype(float),packet['bank'].astype(float)
    require(np.all((p>0)&(p<1)) and np.all(heads>0),'Probability support')
    field = packet['field'][:n]
    _,idx,count = np.unique(field,return_inverse=True,return_counts=True)
    wt = n/(len(count)*count[idx])
    def odds(values):
        return logit(values.clip(1.e-5,.99999))
    risk = odds(p)
    split = heads[:,2:].sum(1)
    timing = heads[:,2:]/split[:,None]
    features = np.column_stack([np.ones(len(x)),risk,risk-odds(bank[:,0]),
        odds(bank[:,1])-odds(bank[:,0]),odds(bank[:,2:9])-risk[:,None],
        odds(split)-risk,odds(heads[:,1]/heads[:,:2].sum(1)),odds(timing[:,:2].sum(1)),
        p/(p+.10),np.log1p(x[:,1]),x[:,[2,6,17,18,23,24]]])
    center = (wt/n)@features[:n]
    scale = np.sqrt((wt/n)@((features[:n]-center)**2)).clip(1.e-6)
    features = np.clip((features-center)/scale,-4.,4.)
    features[:,0] = 1.
    slope = features[:,[0,1,13,18,20]]
    if mode=='hist_binary':
        timing = np.ones((len(x),1))
        features = np.delete(features,13,axis=1)
        slope = features[:,:0]
    elif mode=='hist_no_loss':
        features = np.delete(features,12,axis=1)
    mass = timing*p[:,None]
    offset = np.log(mass.clip(1.e-15)/(1-mass.cumsum(1)).clip(1.e-15))
    _,image = np.unique(np.c_[field,hour[:n]],axis=0,return_inverse=True)
    return Hazard(features,slope,offset,wt,image,packet['calibration'],mode)


class Hazard:
    """One local objective, with images retained as distinct risk sets."""
    def __init__(self,x,z,offset,wt,image,y,mode):
        self.x,self.z,self.offset = x,z,offset
        self.n,self.width = len(y),x.shape[1]+z.shape[1]
        self.wt = wt
        self.mix = {'hist_marginal':0.,'hist_race':1.}.get(mode,.5)
        self.time = np.array([0.] if mode=='hist_binary' else [-.75,-.25,.25,.75])
        labels = y[:,None]
        self.event = labels>=2 if mode=='hist_binary' else labels==np.arange(2,6)
        self.risk = (labels<2)|(labels>=2+np.arange(len(self.time)))
        if mode=='hist_resolved':
            self.risk &= labels!=1
        require(np.all((~self.event)|self.risk),'Event outside risk set')
        # Flatten only those image/lead combinations having at least one split.
        group = (len(self.time)*image[:,None]+np.arange(len(self.time))).ravel()
        events = np.flatnonzero(self.event)
        levels,group_id = np.unique(group,return_inverse=True)
        counts = np.bincount(group_id[events],minlength=len(levels))
        self.eligible = np.flatnonzero(self.risk.ravel()&(counts[group_id]>0))
        self.groups = group_id[self.eligible]
        self.tied = self.event.ravel()[self.eligible]
        self.index = np.repeat(np.arange(len(counts)),counts)
        self.frac = (np.arange(len(events))-(counts.cumsum()-counts)[self.index])/counts[self.index]
        self.total = len(counts)
        self.replicate = np.bincount(group_id[events],weights=wt[events//len(self.time)],
                                     minlength=self.total)[self.index]/counts[self.index]

    def change(self,coef,rows):
        split = self.x.shape[1]
        return (self.x[rows]@coef[:split])[:,None]+np.outer(self.z[rows]@coef[split:],self.time)

    def loss(self,coef):
        rows = slice(0,self.n)
        eta = self.offset[rows]+self.change(coef,rows)
        cost,delta = 0.,np.zeros_like(eta)
        if self.mix<1.:
            prob = expit(eta)
            w = (1-self.mix)*self.risk*self.wt[:,None]
            cost = -np.sum(w*np.log(np.where(self.event,prob,expit(-eta)).clip(1.e-200)))
            delta = w*(prob-self.event)
        if self.mix and len(self.eligible):
            # For tie step l, downweight all tied events by l/d. The two
            # denominator derivatives are the sums of 1/Z and (l/d)/Z.
            def totals(values):
                return np.bincount(self.groups,weights=values,minlength=self.total)[self.index]
            raw = eta.ravel()[self.eligible]
            odds = np.exp(raw)
            den = totals(odds)-self.frac*totals(odds*self.tied)
            factor = self.mix*self.replicate
            def aggregate(values):
                return np.bincount(self.index,weights=values,minlength=self.total)[self.groups]
            row_w = self.mix*self.wt[self.eligible//len(self.time)]*self.tied
            cost += factor@np.log(den)-row_w@raw
            term = aggregate(factor/den)-self.tied*aggregate(factor*self.frac/den)
            delta.flat[self.eligible] += odds*term-row_w
        gradient = np.r_[self.x[rows].T@delta.sum(1),self.z[rows].T@(delta@self.time)]
        return float(cost),gradient

    def predict(self,coef):
        rows = slice(self.n,None)
        eta = self.offset[rows]+np.clip(self.change(coef,rows),-np.log(6.),np.log(6.))
        return 1-np.prod(expit(-eta),axis=1)


def fit(models,mode):
    # The local control must also isolate line searches and stopping decisions.
    if mode=='hist_local':
        answers = [fit([model],'hist_shared') for model in models]
        weights = np.vstack([beta[0] for beta,_ in answers])
        details = [record for _,record in answers]
        return weights,dict(coef=weights.tolist(),objective=sum(row['objective'] for row in details),
                            gradient=max(row['gradient'] for row in details),
                            iterations=[row['iterations'] for row in details])
    shared = mode=='hist_shared'
    def unpack(vector):
        return np.repeat(vector[None],len(models),axis=0) if shared else vector.reshape(2,-1)
    def objective(vector):
        beta = unpack(vector)
        rows = [model.loss(x) for model,x in zip(models,beta,strict=True)]
        value = sum(v[0] for v in rows)
        grad = np.stack([v[1] for v in rows])
        if shared:
            reg = 32*(vector@vector)
            derivative = grad.sum(0)+64*vector
        else:
            # Eliminate the common coefficient vector analytically.
            common = 128*beta.sum(0)/(32+256)
            reg = 32*(common@common)+128*np.sum((beta-common)**2)
            derivative = (grad+256*(beta-common)).ravel()
        return value+reg, derivative
    size = models[0].width*(1 if shared else 2)
    result = minimize(objective,np.zeros(size),jac=True,method='L-BFGS-B',
                      options=dict(ftol=1.e-15,gtol=1.e-6,maxiter=600,maxls=40))
    gradient = float(abs(result.jac).max())
    require(result.success and gradient < .008, f'{mode} {gradient} {result.message}')
    beta = unpack(result.x)
    return beta,dict(coef=beta.tolist(),objective=result.fun,iterations=result.nit,gradient=gradient)


def assign(values,ordering,field,hour):
    return prev.assign(values,ordering,field,hour)


def issue(pin,index):
    freeze(pin)
    sites = PAIRS[index]
    samples = [context(s) for s in sites]
    outputs = [[],[]]
    records = {}
    for mode in MODES:
        models = [prepare(p,mode) for p in samples]
        coef,report = fit(models,mode)
        records[mode] = report
        for array,model,row in zip(outputs,models,coef,strict=True):
            array.append(model.predict(row))
        print(mode,report['iterations'],report['gradient'],flush=True)
        del models
    published = {}
    for site,sample,out in zip(sites,samples,outputs,strict=True):
        if index and site=='Granada':
            continue
        n = len(sample['calibration'])
        fields,hour = sample['field'][n:],sample['hour'][n:]
        p,current = sample['p'][n:],out[-1]
        rank = assign(p,current,fields,hour)
        level = assign(current,p,fields,hour)
        matrix = np.column_stack([*out[:-1],rank,level,current])
        require(np.isfinite(matrix).all() and matrix.min()>=0 and matrix.max()<=1,'Risk bounds')
        path = HOME/(site+'.npz')
        with path.open('xb') as f:
            np.savez(f,key=sample['key'][n:],field=fields,hour=hour,names=NAMES,pred=matrix,
                     birth=sample['x'][n:,2])
        published[site] = dict(file=b.digest(path),queries=len(fields))
    freeze(pin)
    pilot = {s:dict(rows=len(z['calibration']),splits=int((z['calibration']>=2).sum()),
                    interruptions=int((z['calibration']==1).sum())) for s,z in zip(sites,samples)}
    record = dict(study=922,sites=sites,pilot=pilot,lock=pin,prior=PRIOR,models=records,files=published,
                  peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print('Pair',save(HOME/f'pair{index}.json',record),flush=True)


def seal(pin,pins):
    freeze(pin)
    published = {}
    for i,sha in enumerate(pins):
        record = json.loads(b.checked(HOME/f'pair{i}.json',sha).read_text())
        require(record['lock']==pin and tuple(record['sites'])==PAIRS[i] and record['prior']==PRIOR
                and tuple(record['models'])==MODES,'Wrong fit')
        for site,item in record['files'].items():
            b.checked(HOME/(site+'.npz'),item['file'])
            require(site not in published and item['queries']==b.SITES[site][0],'Wrong output')
            published[site] = item
    require(len(pins)==2 and list(published)==list(b.SITES),'Missing forecast')
    release = dict(study=922,lock=pin,pairs=pins,sites=published,prior=PRIOR,names=NAMES)
    print('Issued',save(HOME/'issued.json',release),flush=True)


if __name__=='__main__':
    if sys.argv[2]=='seal':
        seal(sys.argv[1],sys.argv[3:])
    else:
        issue(sys.argv[1],int(sys.argv[2]))
