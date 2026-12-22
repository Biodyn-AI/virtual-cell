"""1019. Predict which innovations in same-day single measurements transfer to combinations."""
from pathlib import Path
import json
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from scripts import systems_growth_gradients_score as prior
from scripts import systems_growth_consensus as fit
from scripts import systems_growth_repeats_data as history
from scripts.systems_growth_signal import training

base,grid,identity = prior.base,prior.src.grid,prior.src.identity
PARENT = '090e2811f9a19d5e5726e1e10067e36be1ccce98c46bc6fb452d84bcec0605c4'
PLAN = 'b9efb9fabb51c532face45735fd93a1e679c73671f6b6e9105f77e2aa51f864c'
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-persistence'
MODES = ['separate','middle','historical','deviations','normal','direct','pooled','ridge','tree','full']
NAMES = [k+'1019' for k in MODES[:-1]]+['persistence1019']


def normalize(h):
    n,mad = h[:,:,4],h[:,:,5]
    factor = np.sqrt(n/(1.+n)/(36.+(1.4826*mad)**2))
    return np.arcsinh(h[:,:,:3]*factor[:,:,None]).reshape(-1,6)


def scatter(z,w,ok,steps):
    use = ok[:len(w)].all(1)
    a = z[:len(w)][use]
    x = np.vstack([a,np.roll(a,3,axis=1)])
    weights = np.tile(w[use],2)
    weights /= weights.sum()
    mass = weights
    for step in range(steps+1):
        cov = (x.T*mass)@x+.05*np.eye(6)
        if step<steps:
            mass = weights*11./(5.+((x@np.linalg.inv(cov))*x).sum(1))
    return cov


def conditional(z,cov,ok,mode):
    """Use precision diagonals for all conditional predictions within a support pattern."""
    out = np.zeros((len(z),2,4))
    if mode=='separate':
        cov = cov*np.kron(np.eye(2),np.ones((3,3)))
    for pattern in ((True,True),(True,False),(False,True)):
        rows = (ok==pattern).all(1)
        if not rows.any():
            continue
        coords = np.repeat(pattern,3)
        if mode=='middle':
            coords &= np.arange(6)%3==1
        x = z[rows][:,coords]
        precision = np.linalg.inv(cov[coords][:,coords])
        t = x@precision
        distance = (x*t).sum(1)
        for j in np.flatnonzero(pattern):
            k = int(coords[:3*j+1].sum())
            delta = t[:,k]/precision[k,k]
            scatter = (5.+(distance-t[:,k]*delta).clip(min=0.))/(4.+x.shape[1])
            scale = np.sqrt((1. if mode=='normal' else scatter)/precision[k,k])
            r = delta/scale
            central = r/(1.+r*r/5.)
            out[rows,j] = np.column_stack([x[:,k]-delta,np.broadcast_to(scale,r.shape),central,r-central])
    return out


def features(s,h,z,cov,mode):
    n,mad = h[:,:,4:5],h[:,:,5:6]
    cur = s.reshape(-1,2,3)
    med = cur-h[:,:,:3]
    blocks = [np.arcsinh((100.-med)/25.),np.log1p(n)/3.,np.arcsinh(mad/10.)]
    if mode!='historical':
        diff = z.reshape(-1,2,3)
        blocks.append(diff[:,:,[0,2]])
        blocks.append(diff[:,:,1:2] if mode=='deviations' else conditional(z,cov,n[:,:,0]>0,mode))
    units = np.concatenate(blocks,axis=2).clip(-3.,3.)*(n>0)
    # A tied pair contributes the same average to both slots.
    middle = s[:,1::3]
    flag = middle==middle.max(1,keepdims=True)
    split = (flag/flag.sum(1,keepdims=True))[:,:,None]
    return np.column_stack([(units*split).sum(1),(units*(1.-split)).sum(1)])


def design(p,s,raw,w,ok,mode):
    reference = p[:,4:7].mean(1,keepdims=True)
    level = ((reference-70.)/35.).clip(-3.,3.)
    x = np.column_stack([raw,raw*level,raw*(s[:,1::3].max(1,keepdims=True)>110.)])
    a = np.column_stack([np.ones(len(s)),level,(p-reference)/5.,np.arcsinh((100.-s)/25.)]).clip(-3.,3.)
    visible = ok.any(1)
    b = np.zeros((a.shape[1],x.shape[1]))
    if mode!='direct':
        u = a[:len(w)]
        v = u.T*(w*visible[:len(w)])
        b = np.linalg.solve(v@u+.001*np.diag(np.arange(u.shape[1])!=0),v@x[:len(w)])
    return (x-a@b)*visible[:,None],b


def summaries(s):
    signed = history.release('nci_replicates_historical',history.REP,'historical.sha256','2026-12-17-nci-replicates/')
    offset,parts = 0,[]
    for phase in ('development','held'):
        for site in ('FF','FG'):
            rows,raw,labels,_,_,_ = grid.source.data(site,phase)
            r = rows.iloc[len(labels):]
            flip = (r['first'].astype(str)>r.second.astype(str)).to_numpy()
            with np.load(signed(site+'_'+phase+'_history.npz')) as z:
                np.testing.assert_array_equal(z['ids'],r.center)
                h = z['matched']
            readings = raw[len(labels):,:,:3]
            readings[flip] = readings[flip][:,::-1]
            np.testing.assert_array_equal(readings.reshape(-1,6),s[offset:offset+len(h)])
            assert h.shape==(len(r),2,6) and np.isfinite(h).all() and (h[:,:,4:]>=0).all()
            assert (h[h[:,:,4]==0.]==0.).all()
            h[flip] = h[flip][:,::-1]
            parts.append(h)
            offset += len(h)
            print(site,phase,len(h),int((h[:,:,4]>0).all(1).sum()),flush=True)
    assert offset==len(s)
    return np.vstack(parts)


def issue():
    assert __debug__ and base.digest(Path('docs/systems_growth_persistence_plan.md'))==PLAN
    banks = prior.load(PARENT)
    ids,p,y,w,s,count = training(banks)
    m = len(y)
    h = summaries(s)
    z,ok = normalize(h),h[:,:,4]>0
    which = np.arange(m)>=len(base.roster('FF','development'))
    np.testing.assert_allclose(w[which].sum(),.5)
    reference = p[:m,4:7].mean(1)
    target = y-reference
    errors = np.column_stack([p[:m,4:7],reference])-y[:,None]
    cov,normal = scatter(z,w,ok,8),scatter(z,w,ok,0)
    root = OUT/'issued'
    root.mkdir()
    parameters = dict(ids=ids,cov=cov,normal=normal)
    changes = []
    for mode in MODES:
        f = features(s,h,z,normal if mode=='normal' else cov,mode)
        design_x,b = design(p,s,f,w,ok,mode)
        parameters['project_'+mode] = b
        train,test = design_x[:m],design_x[m:]
        if mode=='tree':
            tree = HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.05,
                   max_iter=140,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=2.,
                   early_stopping=False,random_state=10192)
            tree.fit(train,target,sample_weight=m*w)
            delta = tree.predict(test)*ok[m:].any(1)
            np.savez(root/'tree.npz',initial=tree._baseline_prediction,
                     **{str(i):branch[0].nodes for i,branch in enumerate(tree._predictors)})
        else:
            if mode=='ridge':
                gram = train.T*w
                beta = np.linalg.solve(gram@train+.03*np.eye(train.shape[1]),gram@target)
            else:
                beta = fit.solve(train,errors,w,which,mode!='pooled')
            parameters['beta_'+mode] = beta
            delta = test@beta
        changes.append(delta)
        print(mode,float(np.mean(abs(delta))),flush=True)
    np.savez(root/'training.npz',**parameters)
    delta = np.column_stack(changes)
    assert delta.shape==(15147,10) and np.isfinite(delta).all() and (delta[~ok[m:].any(1)]==0.).all()
    duplicate = {}
    i = 0
    for site in ('FF','FG'):
        rows,labels,pred = banks[site]
        j = i+len(rows)
        values = pred[:,[labels.index('copula998')]]+delta[i:j]
        duplicate[site] = identity(np.column_stack([pred,values]))
        np.savez(root/(site+'.npz'),ids=rows.center.to_numpy(),names=NAMES,values=values,
                 dates=h[m+i:m+j,:,4],donors=count[m+i:m+j],high=s[m+i:m+j,1::3].max(1))
        i = j
    files = {f.name:base.digest(f) for f in sorted(root.glob('*.npz'))}
    record = dict(study=1019,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                  history=grid.HISTORY,replicates=history.REP,duplicate=duplicate,numpy=np.__version__)
    path = root/'issued.json'
    path.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(base.digest(path))


if __name__=='__main__':
    issue()
