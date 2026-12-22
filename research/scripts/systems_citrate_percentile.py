"""985. Learn from calibration errors on other compound distributions in the same specimen."""
from pathlib import Path
import json
import sys
import numpy as np

from scripts import systems_citrate_latent as prior
from scripts import systems_citrate_tails as tails
from scripts.systems_citrate_generator import CORE
from scripts import systems_citrate_pools as pools
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

sets,base = prior.sets,prior.base
PLAN = 'd5c1d71959aaf1c035784603c26d502744c728e8683f0741154cce42141c81d0'
PROTO = 'docs/systems_citrate_percentile_plan.md'
CODE = ('scripts/systems_citrate_percentile.py','scripts/systems_citrate_percentile_score.py',
        'tests/test_systems_citrate_percentile.py',*prior.CODE)
PRIOR_ISSUE = '34a3e00ed6fe1778fdf882358f309ae147caf584d6920fd52fa5e34f5449044c'
MODES = ('calibration','raw_source','count_axis','rotate_curve','equal_sources',
         'shared_slope','direct_curve','full')
NAMES = ['percentile985/'+k for k in MODES[:-1]]+['percentile985']


def companions(x,h,sizes,omit):
    """Mask the target for the entire 969 transfer, then mask each source to forecast it."""
    ctx = tails.source(x,h,sizes)
    if omit is not None:
        ctx['valid'][:,omit] = False
    records = []
    for j,c in enumerate(sizes):
        if j==omit:
            continue
        target = x[:,j,:c]
        ref = h[:,j,:c]
        observed,match = sets.model.shares(target),sets.model.shares(ref)
        valid = ctx['valid'][:,j]
        m,b = target[:,1:].sum(1),ref[:,1:].sum(1)
        weight = valid*(m/(m+.02))*(b/(b+.02))
        # The old predictor uses valid for both proposing and testing sources.
        # When all other companions are unavailable, copy this source's reference.
        keep = ctx['valid'].sum(1)>valid.astype(int)
        small = {k:ctx[k][keep] if k=='valid' else tuple(a[keep] for a in ctx[k])
                 for k in ('valid',False)}
        small['widths'] = ctx['widths']
        estimate = match.copy()
        estimate[keep] = tails.predict(small,match[keep],'full',j)
        records.append((estimate,observed,match,weight))
    return records


def contexts(full,widths,ncol):
    ctx = prior.contexts(full,widths,ncol)
    sizes = [4,5,6,4,5,6,*widths]
    ctx['sources'] = {j:companions(ctx['x'],ctx['h'],sizes,j) for j in [None,*range(len(sizes))]}
    return ctx


def proposal(start,a,b,count_axis):
    """Allocate observed source mass to intersecting intervals of the forecast CDF."""
    def smooth(x):
        return (x+.001)/(x.sum(1,keepdims=True)+.001*x.shape[1])
    predicted,actual = smooth(a),smooth(b)
    if count_axis:
        k = min(start.shape[1],a.shape[1])
        out = start.copy()
        out[:,:k] += actual[:,:k]-predicted[:,:k]
        out[:,-1] += (actual[:,k:]-predicted[:,k:]).sum(1)
        return prior.project(out)
    top = predicted.cumsum(1)[:,None,:]
    upper = start.cumsum(1)[:,:,None]
    length = np.minimum(top,upper)-np.maximum(top-predicted[:,None,:],upper-start[:,:,None])
    moved = np.sum(np.maximum(length,0.)*(actual/predicted)[:,None,:],axis=2)
    # Remove roundoff accumulated where two cumulative boundaries meet.
    return moved/moved.sum(1,keepdims=True)


def proposals(start,sources):
    keys = ('full','raw_source','count_axis','equal_sources')
    sums = {k:np.zeros_like(start) for k in keys}
    total,number = np.zeros((2,len(start),1))
    for a,b,p,weight in sources:
        c,j = start.shape[1],a.shape[1]
        alpha = 1. if c==j else .5 if min(c,j)>=4 else .1
        w = alpha*weight[:,None]
        q = proposal(start,a,b,False)
        sums['full'] += w*q
        sums['raw_source'] += w*proposal(start,p,b,False)
        sums['count_axis'] += w*proposal(start,a,b,True)
        sums['equal_sources'] += (w>0)*q
        total += w
        number += w>0
    for key in keys:
        den = number if key=='equal_sources' else total
        sums[key] = np.divide(sums[key],den,out=start.copy(),where=den>0)
    return sums


def adjust(A,p,truth,u,w,train,held,q,mode):
    """Fit signed, zero-sum responses to a common calibration curve and its channels."""
    if mode=='direct_curve':
        return q[held]
    c = A.shape[1]
    H = np.eye(c)-1./c
    def normalized(vector):
        return vector/max(1.e-6,np.sqrt(u@(vector[train]**2).sum(1)))
    blocks = [np.broadcast_to(.25*H,(len(A),c,c)),.25*normalized(p-A)[:,:,None]]
    if mode!='calibration':
        z = normalized(q-A)
        if mode=='rotate_curve':
            z[train] = np.roll(z[train],1,axis=0)
        blocks.append(.5*z[:,:,None])
        if mode!='shared_slope':
            blocks.append(.2*H[None]*z[:,None,:])
    design = np.concatenate(blocks,axis=2)
    err = truth-A[train]
    unit = max(1.e-6,np.sqrt(u@(err**2).mean(1)))
    X = design[train].reshape(-1,design.shape[2])
    y = err.ravel()/unit
    coef = np.zeros(X.shape[1])
    for _ in range(8):
        eff = np.repeat(w,c)/np.hypot(.1,y-X@coef)
        normal = X.T*eff
        coef = np.linalg.solve(normal@X+np.eye(len(coef)),normal@y)
    return prior.project(A[held]+unit*(design[held]@coef))


def calibrate(d,held,sources,start,ref,eligible,amount,truth):
    use = (~held)&eligible
    if not use.any():
        return np.tile(start[held],(len(MODES),1,1)),True
    u = prior.donor_weights(d[use])
    wt = u*amount[use]
    wt /= wt.sum()
    forecasts = proposals(start,sources)
    return np.stack([adjust(start,ref,truth[use],u,wt,use,held,forecasts.get(k,forecasts['full']),k)
                     for k in MODES]),False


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
    loss = prior.masked_loss(context,aux)
    # Confirm that omitting the new adjustment recovers the earlier calibration.
    old = root.parent/'2026-12-19-systems-citrate-latent'
    receipt = sets.record(old/'issued.json',PRIOR_ISSUE)['sites'][site]
    with np.load(sets.checked(old/(site+'_pred.npz'),receipt['file'])) as f:
        np.testing.assert_equal(rows,f['rows'])
        np.testing.assert_equal(context['valid'],f['valid'])
        require(f['compounds'].tolist()==compounds,'Wrong compound order')
        j = f['names'].tolist().index('latent975/intercept')
        gap = max(abs(f['pred'][j]-prediction[0]).max(),abs(f['conditional'][:,:,j]-aux[:,:,0]).max())
        require(gap<1.e-12,'Wrong calibration control')
    file = root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=prediction,aux=loss,conditional=aux,valid=context['valid'],
                 compounds=compounds,rows=rows,roster=roster)
    return dict(file=digest(file),roster=roster,donors=len(series),rows=len(d),
                gradient=gradient,old_gap=delta,calibration_gap=gap,absent=empty)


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
        json.dump(dict(plan=PLAN,code=code,study=985,previous=pools.PARENT,methods=NAMES,sites=sites),
                  out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
