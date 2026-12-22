"""975. Estimate target errors from patterns shared across other compounds."""
from pathlib import Path
import json
import sys
import numpy as np

from scripts import systems_citrate_tails as prior
from scripts.systems_citrate_generator import CORE
from scripts import systems_citrate_pools as pools
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

sets,base = prior.sets,prior.base
PLAN = '3906a0a7b3f8c64847fb09a8161f705f5469c7f6eb09cbeff495636485e3e296'
PROTO = 'docs/systems_citrate_latent_plan.md'
CODE = ('scripts/systems_citrate_latent.py','scripts/systems_citrate_latent_score.py',
        'tests/test_systems_citrate_latent.py',*prior.CODE)

PRIOR_ISSUE = '8c9e4e95b8d65deec864570499264cd35c23682d1375aba5f56bec561a255f60'
MODES = ('linear','pca','intercept','unpaired','no_reference','shifted','matched','full')
NAMES = ['latent975/'+k for k in MODES[:-1]]+['latent975']
MAPS = ('linear','pca','unpaired','full')


def donor_weights(ids):
    _,index,count = np.unique(ids,return_counts=True,return_inverse=True)
    return 1./(count[index]*len(count))


def operators(x,h,train,u,mode):
    """One training-centered map per view. No compound interaction happens here."""
    def shape(a):
        mass = a[:,:,1:].sum(2)
        return mass,np.sqrt(a[:,:,1:]/np.where(mass>0,mass,1.)[:,:,None])
    m,a = shape(x)
    r,b = shape(h)
    if mode=='unpaired':
        channel,amount,ok = a,.25*np.log(m+.02),m>0
    else:
        channel,amount,ok = a-b,.25*np.log((m+.02)/(r+.02)),(m>0)&(r>0)
    vectors = np.concatenate([channel,amount[:,:,None],.25*ok[:,:,None]],axis=2)*ok[:,:,None]
    output = []
    s = np.sqrt(u)
    for view in vectors.transpose(1,0,2):
        z = view-u@view[train]
        if mode=='linear':
            K = z@z[train].T
        else:
            bandwidth = max(.01,u@(z[train]**2).sum(1))
            delta = z[:,None]-z[train][None]
            K = np.exp(-(delta*delta).sum(2)/(2.*bandwidth))
        K -= K@u[:,None]
        K -= u@K[train]
        L = K*s/max(.01,u@np.diag(K[train]))
        if mode!='pca':
            G = s[:,None]*L[train]
            L = np.linalg.solve(G+.1*np.eye(len(u)),L.T).T
        output.append(L)
    return np.stack(output)


def coordinates(views,train,u,omit):
    """Never include the target, even on training rows. Resolve ties by retaining all."""
    pooled = views[np.arange(len(views))!=omit].mean(0) if omit is not None else views.mean(0)
    agreement = np.sqrt(u[:,None])*pooled[train]
    eigen,U = np.linalg.eigh((agreement+agreement.T)/2.)
    retain = (eigen>1.e-9)&(eigen>=eigen[-min(3,len(u))]-1.e-10)
    score = (pooled@U[:,retain])/np.sqrt(eigen[retain])
    return score,eigen[retain]


def project(z):
    order = np.sort(z,axis=1)[:,::-1]
    threshold = ((order.cumsum(1)-1)/np.arange(1,z.shape[1]+1)).max(1)
    return np.maximum(z-threshold[:,None],0.)


def correct(start,ref,truth,u,w,train,held,z,mode):
    """Fit only eligible training targets. Each update solves its own ridge problem."""
    if mode=='matched':
        start = ref
    if mode=='intercept':
        z = z[:,:0]
    if mode=='shifted':
        z = z.copy()
        z[train] = np.roll(z[train],1,axis=0)
    c = start.shape[1]
    H = np.eye(c)-1./c
    inputs = np.column_stack([.35*z,np.full(len(z),.25)])
    X = (inputs[:,None,:,None]*H[None,:,None,:]).reshape(len(z),c,-1)
    if mode!='no_reference':
        toward = ref-start
        scale = max(1.e-6,np.sqrt(u@(toward[train]**2).sum(1)))
        X = np.concatenate([X,(.25/scale)*toward[:,:,None]],axis=2)
    err = truth-start[train]
    unit = max(1.e-6,np.sqrt(u@(err**2).mean(1)))
    A = X[train].reshape(-1,X.shape[2])
    y = err.ravel()/unit
    coef = np.zeros(A.shape[1])
    for _ in range(8):
        eff = np.repeat(w,c)/np.hypot(.1,y-A@coef)
        normal = A.T*eff
        coef = np.linalg.solve(normal@A+np.eye(len(coef)),normal@y)
    return project(start[held]+unit*(X[held]@coef))


def calibrate(d,held,views,target,start,ref,eligible,amount,truth):
    # The outer training roster defines representation, the target-specific subset fits the response.
    use = (~held)&eligible
    if not use.any():
        return np.tile(start[held],(len(MODES),1,1)),True,0
    u = donor_weights(d[use])
    wt = u*amount[use]
    wt /= wt.sum()
    outer = donor_weights(d[~held])
    factors = {name:coordinates(value,~held,outer,target)[0] for name,value in views.items()}
    predictions = []
    for mode in MODES:
        z = factors.get(mode,factors['full'])
        predictions.append(correct(start,ref,truth[use],u,wt,use,held,z,mode))
    return np.stack(predictions),False,factors['full'].shape[1]


def contexts(full,widths,ncol):
    visible = full[:,:ncol]
    ref = visible-full[:,ncol:2*ncol]
    require(ref.min()>=-1.e-12 and ref.max()<=1.+1.e-12,'Invalid companion tissue')
    known = full[:,2*ncol:2*ncol+6]
    require(known.min()>=0 and known.sum(1).min()>0,'Missing citrate reference')
    np.testing.assert_allclose(known.sum(1),1.-ref[:,9],atol=1.e-10,rtol=0.)
    sizes = [4,5,6,4,5,6,*widths]
    x = np.zeros((len(full),len(sizes),6))
    h = np.zeros_like(x)
    for j,c in enumerate(sizes):
        pos = sum(sizes[:j])+int(j>=2)
        x[:,j,:c] = visible[:,pos:pos+c]
        h[:,j,:c] = ref[:,pos:pos+c].clip(0,1)
    ctx = prior.source(x,h,sizes)
    starts = []
    for j,c in enumerate(sizes):
        p = sets.model.shares(h[:,j,:c])
        p[p.sum(1)==0] = 1./(c-1)
        q = prior.predict(ctx,p,'full',j)
        starts.append((p,q))
    return dict(valid=ctx['valid'],x=x,h=h,match=known/known.sum(1,keepdims=True),starts=starts)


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
    x,h = context['x'],context['h']
    views = {name:operators(x,h,train,uniform,name) for name in MAPS}
    prediction,empty,rank = calibrate(d,held,views,None,start,context['match'],train,m,y/m[:,None])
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
        pred,absent,_ = calibrate(d,held,views,j,q,p,context['valid'][:,j],amount,target)
        auxiliary[:,j,:,:c] = pred.transpose(1,0,2)
        missing += int(absent)
    return prediction*m[held,None],start[held]*m[held,None],gradient,auxiliary,missing,rank


def masked_loss(ctx,aux):
    require(np.isfinite(aux).all() and aux.min()>=0 and abs(aux.sum(3)-1.).max()<1.e-10,
            'Invalid masked predictions')
    positive = ctx['x'][:,:,1:]
    amount = positive.sum(2)
    loss = .5*abs(aux*amount[:,:,None,None]-positive[:,:,None]).sum(3)
    return loss*ctx['valid'][:,:,None]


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
    empty,ranks = 0,[]
    for i,person in enumerate(np.unique(d)):
        held = d==person
        masked = y.copy()
        masked[held] = np.nan
        prediction[:,held],check,gradient,aux[held],absent,rank = fit(held,d,nested[i],outer,masked,context)
        empty += absent
        ranks.append(rank)
        series.append((gradient,abs(check-anchor[held]).max()))
    gradient,delta = np.max(series,axis=0)
    require(delta<1.e-11 and len(series)==latest['donors'] and prediction.min()>=0 and
            abs(prediction.sum(2)-anchor.sum(1)).max()<1.e-12,'Invalid conditional profiles')
    loss = masked_loss(context,aux)
    # Authenticate and reproduce the starting conditional shape errors independently of the new fit.
    old = root.parent/'2026-12-19-systems-citrate-tails'
    receipt = sets.record(old/'issued.json',PRIOR_ISSUE)['sites'][site]
    with np.load(sets.checked(old/(site+'_pred.npz'),receipt['file'])) as f:
        np.testing.assert_equal(rows,f['rows'])
        np.testing.assert_equal(context['valid'],f['valid'])
        require(f['compounds'].tolist()==compounds,'Wrong compound order')
        baseline = np.zeros_like(aux[:,:,:1])
        for j,(_,q) in enumerate(context['starts']):
            baseline[:,j,0,:q.shape[1]] = q
        gap = abs(masked_loss(context,baseline)[:,:,0]-f['aux'][:,:,-1]).max()
        require(gap<1.e-12,'Wrong masked anchor')
    file = root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=prediction,aux=loss,conditional=aux,valid=context['valid'],
                 compounds=compounds,rows=rows,roster=roster)
    return dict(file=digest(file),roster=roster,donors=len(series),rows=len(d),
                gradient=gradient,old_gap=delta,aux_gap=gap,absent=empty,ranks=ranks)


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
        json.dump(dict(plan=PLAN,code=code,study=975,previous=pools.PARENT,methods=NAMES,sites=sites),
                  out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
