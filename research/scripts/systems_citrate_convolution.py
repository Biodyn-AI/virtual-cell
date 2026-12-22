"""993. Partially pooled convolution of errors at nearby positive isotope counts."""
from pathlib import Path
import json
import sys
import numpy as np

from scripts import systems_citrate_percentile as prior
from scripts.systems_citrate_generator import CORE
from scripts import systems_citrate_pools as pools
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

sets,base,contexts,latent = prior.sets,prior.base,prior.contexts,prior.prior
PLAN = 'a1bb4b3c5193a7ad7cd5515278a619ecfeb7f3987bcbea82a0e81a36e9755445'
PROTO = 'docs/systems_citrate_convolution_plan.md'
CODE = ('scripts/systems_citrate_convolution.py','scripts/systems_citrate_convolution_score.py',
        'tests/test_systems_citrate_convolution.py',*prior.CODE)
PRIOR_ISSUE = '0f3bb51f27d00453bf0b506f76f350c60fe0c273e3816310ad56b4cb22011cb6'
MODES = ('aligned','common','ungated','cycled','reference','reversed','uncalibrated','full')
NAMES = ['convolution993/'+k for k in MODES[:-1]]+['convolution993']


def signal(sources,c,mode):
    """Keep the identity of each companion and the support of each error."""
    n = len(sources[0][0])
    x = np.zeros((n,len(sources),5))
    total = np.zeros(n)
    def smooth(a):
        return (a+.001)/(a.sum(1,keepdims=True)+.001*a.shape[1])
    for j,(predicted,observed,ref,weight) in enumerate(sources):
        k = observed.shape[1]
        alpha = 1. if k==c else .5 if min(k,c)>=4 else .1
        w = weight*alpha
        total += w
        err = smooth(observed)-smooth(ref if mode=='reference' else predicted)
        x[:,j,:k] = w[:,None]*(err[:,::-1] if mode=='reversed' else err)
    x /= np.where(total>0,total,1.)[:,None,None]
    if mode!='ungated':
        agreement = abs(x.sum(1))/(.01+abs(x).sum(1))
        x *= (.25+.75*agreement)[:,None,:]
    return x


def shift(x,A,offset):
    """Clip the destination and preserve total probability for every source."""
    c = A.shape[1]
    mapping = np.eye(c)[np.clip(np.arange(x.shape[-1])+offset,0,c-1)]
    moved = (x@mapping).transpose(0,2,1)
    return moved-A[:,:,None]*moved.sum(1,keepdims=True)


def design(A,p,x,train,u,mode):
    c = A.shape[1]
    H = np.eye(c)-1./c
    def normalized(vector):
        length = (vector[train]**2).reshape(len(u),-1).sum(1)
        return vector/max(1.e-6,np.sqrt(u@length))
    blocks = []
    for offset in ((0,) if mode=='aligned' else (0,-1,1,-2,2)):
        V = shift(x,A,offset)
        z = normalized(V.sum(2))
        blocks.append((.50,.18,.12)[abs(offset)]*z[:,:,None])
        if mode!='common':
            blocks.append((.35,.15,.10)[abs(offset)]*normalized(V))
        if offset==0:
            blocks.append(.2*H[None]*z[:,None,:])
    features = np.concatenate(blocks,axis=2)
    if mode=='cycled':
        features[train] = np.roll(features[train],1,axis=0)
    if mode=='uncalibrated':
        return features
    return np.concatenate([np.broadcast_to(.25*H,(len(A),c,c)),
                           .25*normalized(p-A)[:,:,None],features],axis=2)


def calibrate(d,held,sources,start,ref,eligible,amount,truth):
    train = (~held)&eligible
    if not train.any():
        return np.tile(start[held],(len(MODES),1,1)),True
    u = latent.donor_weights(d[train])
    w = u*amount[train]
    w /= w.sum()
    c = start.shape[1]
    err = truth[train]-start[train]
    unit = max(1.e-6,np.sqrt(u@(err**2).mean(1)))
    y = err.ravel()/unit
    # Controls change one component each. Fit entirely on eligible training rows.
    signals = {k:signal(sources,c,k) for k in ('full','ungated','reference','reversed')}
    forecasts = []
    for k in MODES:
        matrix = design(start,ref,signals.get(k,signals['full']),train,u,k)
        X = matrix[train].reshape(len(y),-1)
        coef = np.zeros(X.shape[1])
        for _ in range(8):
            wt = np.repeat(w,c)/np.hypot(.1,y-X@coef)
            normal = X.T*wt
            coef = np.linalg.solve(normal@X+np.eye(len(coef)),normal@y)
        forecasts.append(latent.project(start[held]+unit*(matrix[held]@coef)))
    return np.stack(forecasts),False


def fit(held,d,nested,outer,y,context):
    train = ~held
    require(held.dtype==bool and np.unique(d[held]).size==1 and
            not np.intersect1d(d[held],d[train]).size and np.isnan(nested[held]).all() and
            np.isnan(y[held]).all() and np.isfinite(y[train]).all(),'Invalid held fold')
    bank = np.where(held[:,None,None],outer,nested)
    m = bank[:,0].sum(1)
    require(m.min()>0 and bank.min()>=0 and np.isfinite(bank).all(),'Invalid bank')
    np.testing.assert_allclose(bank.sum(2),np.tile(m[:,None],(1,6)),rtol=0.,atol=1.e-10)
    np.testing.assert_allclose(y[train].sum(1),m[train],atol=1.e-10,rtol=0.)
    _,index,count = np.unique(d[train],return_inverse=True,return_counts=True)
    uniform = 1./(count[index]*len(count))
    w = uniform*m[train]
    w /= w.sum()
    anchor = base.choice(bank[train],d[train],y[train])
    shares = bank/m[:,None,None]
    start = np.einsum('ijk,j->ik',shares,anchor)
    r = y[train]/m[train,None]-start[train]
    unit = max(1.e-6,np.sqrt(uniform@(r*r).mean(1)))
    delta = shares-shares.mean(1,keepdims=True)
    norm = max(1.e-6,np.sqrt(uniform@(delta[train]**2).sum((1,2))))
    design = base.design(np.column_stack([delta.reshape(len(y),-1)/norm,np.full(len(y),.5)]),'diagonal')
    coef,gradient,_ = base.solve_fit(design[train],r/unit,w,.25,False,False)
    start = base.project(start+unit*(design@coef))
    x,views = context['x'],context['sources']
    prediction,empty = calibrate(d,held,views[None],start,context['match'],train,m,y/m[:,None])
    require(not empty,'Missing primary targets')
    auxiliary = np.zeros((held.sum(),x.shape[1],len(MODES),x.shape[2]-1))
    missing = 0
    for j,(p,q) in enumerate(context['starts']):
        c = p.shape[1]
        # Only non-held rows are allowed to supply a response or mass for this compound.
        z = x[train,j,:c+1]
        amount = np.full(len(d),np.nan)
        target = np.full_like(p,np.nan)
        amount[train] = z[:,1:].sum(1)
        target[train] = sets.model.shares(z)
        pred,absent = calibrate(d,held,views[j],q,p,context['valid'][:,j],amount,target)
        auxiliary[:,j,:,:c] = pred.transpose(1,0,2)
        missing += int(absent)
    return prediction*m[held,None],start[held]*m[held,None],gradient,auxiliary,missing


def panel(root,site,latest,prev):
    d,y,rows,designs = sets.aligned(root,site,latest)
    full = designs[tuple(prev['measurements'])]
    widths = [v[1] for v in sets.model.LAYOUT[site].values()]
    context = contexts(full,widths,31+sum(2*w-1 for w in widths))
    previous = root.parent/'2026-12-18-citrate-512'
    record512 = sets.record(previous/'issued.json','aebad2448d5744929c59cbd5189b557af6a0e560bad75e5b0b75a53a1cfe3d50')
    record512 = record512['sites'][site]
    roster = latest['roster']
    require(record512['roster']==roster==prev['roster'],'Wrong panel')
    with np.load(sets.checked(previous/(site+'_pred.npz'),record512['pred'])) as f:
        np.testing.assert_array_equal(rows,f['rows'])
        nested,outer = f['training'],f['outer']
    parent = root.parent/'2026-12-18-citrate-543'
    receipt = sets.record(parent/'issued.json','fadc85f13c593a50a69d874c3f221f32403fbd817b408a06e51f1c3120d23c88')
    with np.load(sets.checked(parent/(site+'_pred.npz'),receipt['sites'][site]['pred'])) as f:
        np.testing.assert_array_equal(rows,f['rows'])
        anchor = f['pred'][f['names'].tolist().index('redistribute/diagonal')]
    series = []
    compounds = CORE+list(sets.model.LAYOUT[site])
    prediction = np.full((len(NAMES),len(d),6),np.nan)
    aux = np.full((len(d),len(compounds),len(MODES),5),np.nan)
    empty = 0
    for i,person in enumerate(np.unique(d)):
        held = d==person
        masked = y.copy()
        masked[held] = np.nan
        prediction[:,held],check,gradient,aux[held],absent = fit(held,d,nested[i],outer,masked,context)
        empty += absent
        series.append((gradient,abs(check-anchor[held]).max()))
    gradient,delta = np.max(series,axis=0)
    require(delta<1.e-11 and len(series)==latest['donors'] and prediction.min()>=0 and
            abs(prediction.sum(2)-anchor.sum(1)).max()<1.e-12,'Invalid conditional profiles')
    loss = latent.masked_loss(context,aux)
    # Check eligibility and row order against the original count alignment control.
    old = root.parent/'2026-12-19-systems-citrate-percentile'
    receipt = sets.record(old/'issued.json',PRIOR_ISSUE)['sites'][site]
    with np.load(sets.checked(old/(site+'_pred.npz'),receipt['file'])) as f:
        np.testing.assert_equal(rows,f['rows'])
        np.testing.assert_equal(context['valid'],f['valid'])
        require(f['compounds'].tolist()==compounds,'Wrong compound order')
    require(np.max(abs(aux.sum(3)-1.))<1.e-12 and aux.min()>=0,'Invalid auxiliary shape')
    file = root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=prediction,aux=loss,conditional=aux,valid=context['valid'],
                 compounds=compounds,rows=rows,roster=roster)
    return dict(file=digest(file),roster=roster,donors=len(series),rows=len(d),
                gradient=gradient,old_gap=delta,absent=empty)


def issue(root):
    code = {k:digest(REPO/k) for k in CODE}
    require(__debug__ and digest(REPO/PROTO)==PLAN and
            {line[66:]:line[:64] for line in (root/'program.sha256').read_text().splitlines()}==
            {**code,PROTO:PLAN},'Invalid program')
    earlier = sets.record(root.parent/sets.FOLDER/'issued.json',sets.PREV)
    prev = sets.record(root.parent/'2026-12-19-systems-citrate-subsets'/'issued.json',pools.PARENT)
    sites = {}
    for site in SITES:
        sites[site] = panel(root,site,earlier['sites'][site],prev['sites'][site])
        print(site,sites[site]['old_gap'],flush=True)
    path = root/'issued.json'
    with path.open('x') as out:
        json.dump(dict(plan=PLAN,code=code,study=993,previous=pools.PARENT,methods=NAMES,sites=sites),
                  out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
