"""1015. Infer the start and duration of visible changes preceding a recorded split."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import logit, logsumexp, softmax
from scripts import systems_division_boundary as parent
from scripts import systems_division_renewal as b
from scripts import systems_division_transitions as steps
from scripts.systems_division_pilot import previous
from scripts.systems_division_memory import store_npz
from scripts.systems_division_history import save
from scripts.repeat_live_observation import images

HOME = b.BASE/'2026-12-19-systems-division-countdown'
PLAN = 'e0985f0e017e2bda3219bc8dbdf327337dc6dac4853b5d9f25c45eb3d5e23a12'
PRIOR = 'e62736b7000f635592e87a2b60a3d7ed91c92d05c60b81ddad00725babd37251'
FITS = ('active','fixed','diagonal','backward','changes','joint')
MODES = (*FITS[:-1],'direct','rotate','reverse','twice','raw','joint')
NAMES = tuple('countdown_'+k for k in MODES)


def freeze(pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_countdown_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    old = json.loads(b.checked(parent.HOME/'issued.json',PRIOR).read_text())
    assert old['prior']==parent.PRIOR
    return old


def paths(mode):
    # Axes are future split bin, latent duration, and observable step (newest first).
    t = np.arange(1,5)[:,None,None]+np.arange(4)
    d = np.array([4] if mode=='fixed' else list(range(2,8)))[:,None]
    state = np.select([t>d,t==d,t<=d//2],[0,2,4],default=3)
    return np.minimum(state,2) if mode=='active' else state


def windows(h,cutoff):
    end = cutoff+12 if cutoff<48 else 72
    return np.flatnonzero(h+2<=cutoff),np.flatnonzero((h>=cutoff)&(h<end)&(h%2==0))


def moments(x,weights):
    total = weights.sum()
    return total,weights@x,x.T@(x*weights[:,None])


def gaussian(x,means,covs):
    values = []
    for mean,cov in zip(means,covs):
        v = x.reshape(-1,len(mean))-mean
        norm = np.sum((v@np.linalg.inv(cov))*v,axis=1)
        values.append(-.5*(norm+np.linalg.slogdet(cov)[1]))
    return np.stack(values,axis=1).reshape(len(x),4,len(means))


def fit(obs,y,mode):
    """E step only for witnessed splits. The two other classes have known paths."""
    lookup = np.eye(5)[paths(mode)]
    count = np.bincount(y,minlength=6)+.5
    initial = obs.reshape(-1,obs.shape[2])
    prior = moments(initial,np.full(len(initial),32./len(initial)))
    fixed = [moments(initial,np.repeat(y==k,4).astype(float)) for k in (0,1)]
    event = obs[y>=2]
    bins = y[y>=2]-2
    duration = np.full((len(event),lookup.shape[1]),1./lookup.shape[1])
    choices = lookup[bins]
    for step in range(8):
        active = np.einsum('nd,ndts->nts',duration,choices)
        means,covs = [],[]
        for state in range(5):
            totals = moments(event.reshape(-1,obs.shape[2]),active[:,:,state].ravel())
            if state<2:
                totals = tuple(u+v for u,v in zip(totals,fixed[state]))
            mass,first,second = (u+v for u,v in zip(totals,prior))
            mean = first/mass
            cov = second/mass-np.outer(mean,mean)+.02*np.eye(len(mean))
            means.append(mean)
            covs.append(np.diag(np.diag(cov)) if mode=='diagonal' else cov)
        weights = 8.+duration.sum(0)
        weights /= weights.sum()
        if step<7 and len(event):
            emission = gaussian(event,means,covs)
            loglik = np.einsum('nts,ndts->nd',emission,choices)
            duration = softmax(loglik+np.log(weights),axis=1)
    return np.array(means),np.array(covs),weights,count/count.sum()


def posterior(obs,params,mode):
    means,covs,weights,base = params
    lookup = np.eye(5)[paths(mode)]
    emission = gaussian(obs,means,covs)
    evidence = emission.reshape(len(obs),20)@lookup.reshape(-1,20).T
    split = logsumexp(evidence.reshape(len(obs),4,-1)+np.log(weights),axis=2)
    return softmax(np.c_[emission[:,:,:2].sum(1),split]+np.log(base),axis=1)


def records(site):
    pins = json.loads(b.previous('inputs.json').read_text())['panels']['history_'+site]['inputs']
    def fetch(name):
        rel = f'2026-12-14-division-live-history/{site}/{name}.npz'
        return b.load(b.checked(b.BASE/rel,pins[rel]))
    train,query = fetch('pilot'),fetch('query')
    assert set(train)=={'field','key','x','lag'} and set(query)=={'field','key','x'}
    x,f,key = [np.concatenate((train[k],query[k])) for k in ('x','field','key')]
    n = len(train['lag'])
    h = x[:,0]
    assert h[:n].min()==2 and h[:n].max()==46 and h[n:].min()==48 and h[n:].max()==70
    outcome = np.full(len(x),-1)
    outcome[:n] = b.states(train['lag'],2 if site=='Granada' else 4,'renewal')
    name = 'history_'+site+'.npz'
    digest = b.manifest(steps.HISTORY/'SHA256SUMS',steps.SEQUENCE)[name]
    with np.load(b.checked(steps.HISTORY/name,digest)) as history:
        assert int(history['train_n'])==n
        for k,r in [('hour',h),('field',f),('key',key)]:
            np.testing.assert_equal(history[k],r)
        seq = history['seq'][:,:5].astype(float)
        assert history['mask'][:,:5].all()
    np.testing.assert_allclose(seq[:,0,:2],x[:,15:17],atol=2.e-6,rtol=2.e-6)
    return x.astype(float),f,key,outcome,seq


def observe(x,seq):
    delta = seq[:,:4]-seq[:,1:]
    area = seq[:,:4,0]-(x[:,15]-x[:,13])[:,None]
    speed = np.log1p(4*np.linalg.norm(delta[:,:,2:],axis=2))
    return np.arcsinh(np.dstack([delta[:,:,:2]/.1,speed,area/.3,seq[:,:4,1]/.3]))


def features(x,p,prob,n,direct):
    def odds(a):
        return logit(a.clip(1.e-5,1.-1.e-5))/3
    r = (p-.1)/(p+.1)
    z = odds(np.c_[prob[:,2:].sum(1),prob[:,2],prob[:,3:].sum(1),prob[:,1]])
    scale = (p*(1-p))[:,None]
    values = scale*np.column_stack((z,z*r[:,None]))
    if direct:
        return values
    nuisance = scale*np.c_[np.ones(len(r)),r,r*r,odds(p),x[:,13],x[:,16],x[:,2],np.minimum(24,x[:,1])/12]
    return parent.residual(nuisance,values,n)


def slopes(designs,errors):
    # Eliminate the three local deviations before solving for the shared slopes.
    eye = np.eye(8)
    lhs,rhs = 8*eye,np.zeros(8)
    local = []
    for panel,y in zip(designs,errors):
        x = panel[:len(y)]
        gram = x.T@x
        shrink = 32*np.linalg.inv(gram+32*eye)
        moment = x.T@y
        lhs += shrink@gram
        rhs += shrink@moment
        local.append((shrink,moment))
    shared = np.linalg.solve(lhs,rhs)
    return np.stack([shrink@(shared+moment/32) for shrink,moment in local])


def forward(site,transfer):
    x,f,keys,y,seq = records(site)
    observations = observe(x,seq)
    use = (x[:,0]>=24)&(x[:,0]%2==0)
    n = np.sum(use&(y>=0))
    p = b.load(previous(site+'.npz'))['phase'].astype(float)
    assert p.shape==(use.sum(),) and np.isfinite(p).all()
    packet = b.load(b.checked(parent.parent.HOME/(site+'.npz'),transfer['sites'][site]['file']))
    ids = dict(key=keys[use],field=f[use],hour=x[use,0],birth=x[use,2])
    for key,values in ids.items():
        np.testing.assert_equal(packet[key],values[n:])
    np.testing.assert_equal(packet['names'],parent.parent.NAMES)
    fitted = {}
    probs = []
    for mode in FITS:
        values = observations
        if mode=='backward':
            values = values[:,::-1]
        if mode=='changes':
            values = values[:,:,:3]
        predictions = np.full((use.sum(),6),np.nan)
        for end in (24,36,48):
            pilot,query = windows(x[:,0],end)
            assert y[pilot].min()>=0 and use[query].all()
            params = fit(values[pilot],y[pilot],mode)
            for name,val in zip(('mean','cov','duration','prior'),params):
                fitted[f'{mode}_{end}_{name}'] = val
            q = np.searchsorted(np.flatnonzero(use),query)
            for start in range(0,len(q),16384):
                sl = slice(start,start+16384)
                predictions[q[sl]] = posterior(values[query[sl]],params,mode)
        np.testing.assert_allclose(predictions.sum(1),1.,atol=1.e-12)
        probs.append(predictions)
        print(site,mode,'complete',flush=True)
    return (x[use],p,np.stack(probs)),(y[use][:n]>=2)-p[:n],packet['pred'][:,-1],ids,fitted


def issue(pin):
    prior = freeze(pin)
    transfer = json.loads(b.checked(parent.parent.HOME/'issued.json',prior['prior']).read_text())
    panels,errors,bases,keys,models = zip(*(forward(site,transfer) for site in b.SITES))
    shifts = [{} for _ in panels]
    for mode in (*FITS,'direct'):
        col = -1 if mode=='direct' else FITS.index(mode)
        designs = [features(x,p,prob[col],len(y),mode=='direct')
                   for (x,p,prob),y in zip(panels,errors)]
        beta = slopes(designs,errors)
        for i,(v,y) in enumerate(zip(designs,errors)):
            shifts[i][mode] = v[len(y):]@beta[i]
            models[i]['coef_'+mode] = beta[i]
    files = {}
    for site,panel,a,ids,delta,fit_info in zip(b.SITES,panels,bases,keys,shifts,models):
        n = len(ids['key'])-len(a)
        query = {k:v[n:] for k,v in ids.items()}
        joint = delta['joint']
        rotated = np.empty_like(joint)
        for ix in images(query['field'],query['hour']):
            rotated[ix] = np.roll(joint[ix],1)
        delta.update(rotate=rotated,reverse=-joint,twice=joint,raw=joint)
        matrix = np.column_stack([delta[k] for k in MODES])
        pred = parent.parent.parent.adjust(a[:,None],matrix)
        pred[:,MODES.index('twice')] = 2*pred[:,-1]-a
        pred[:,MODES.index('raw')] = np.minimum(1.,panel[2][-1,n:,2:].sum(1))
        assert pred.shape==(b.SITES[site][0],len(NAMES)) and np.isfinite(pred).all()
        assert pred.min()>=0 and pred.max()<=1.
        stamp = store_npz(HOME/(site+'.npz'),pred=pred,names=NAMES,prob=panel[2],**query,**fit_info)
        files[site] = dict(file=stamp,queries=len(a),pilot=n)
    freeze(pin)
    for site,entry in files.items():
        b.checked(HOME/(site+'.npz'),entry['file'])
    note = dict(study=1015,sites=files,names=NAMES,lock=pin,prior=PRIOR,plan=PLAN,sequence=steps.SEQUENCE)
    print('Issued',save(HOME/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
