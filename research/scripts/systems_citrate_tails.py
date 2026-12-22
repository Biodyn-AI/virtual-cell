"""969. Predict conditional label tails by masked pilot scoring."""
from pathlib import Path
import json
import sys
import numpy as np

from scripts import systems_citrate_cumulants as prior
from scripts import systems_citrate_pools as pools
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

sets,base = prior.sets,prior.base
PLAN = '6f1fc6ecf54e708a525ce19237b8b16797a5a53341b60490153bb62b65ec8247'
PROTO = 'docs/systems_citrate_tails_plan.md'
CODE = ('scripts/systems_citrate_tails.py','scripts/systems_citrate_tails_score.py',
        'tests/test_systems_citrate_tails.py',*prior.CODE)

MODES = ('no_pilot','uniform','additive','no_stay','no_pair','shifted','direct','full')
NAMES = ['tails969/'+s for s in MODES[:-1]]+['tails969']


def change(p,shifts,add):
    """Transfer one proposed tail vector at a time and restore monotonicity via the PMF."""
    tail = p[:,::-1].cumsum(1)[:,::-1][:,None,1:]
    d = shifts[:,:,:p.shape[1]-1]
    if add:
        target = (tail+d).clip(0,1)
    else:
        numerator = tail*np.exp(d)
        target = numerator/(1.-tail+numerator)
    pmf = -np.diff(target,axis=2,prepend=1.,append=0.)
    ordered = np.sort(pmf,axis=2)[:,:,::-1]
    threshold = ((ordered.cumsum(2)-1.)/np.arange(1,p.shape[1]+1)).max(2)
    return np.maximum(pmf-threshold[:,:,None],0.)


def source(x,h,sizes):
    """Save each pilot's gain. A target is explicitly removed from this table before use."""
    widths = np.array(sizes)-1
    valid = (x[:,:,1:].sum(2)>0)&(h[:,:,1:].sum(2)>0)
    require(valid.sum(1).min()>=2,'Too few companions')
    def positive(y):
        mass = y[:,:,1:].sum(2)
        return y[:,:,1:]/np.where(mass>0,mass,1.)[:,:,None]
    actual,ref = positive(x),positive(h)
    context = dict(valid=valid,widths=widths)
    for add in (True,False):
        def tail(y):
            z = y[:,:,::-1].cumsum(2)[:,:,::-1][:,:,1:]
            return z if add else np.log((z+.02)/(1.02-z))
        changes = np.pad(tail(actual)-tail(ref),((0,0),(0,0),(0,1)))
        gains = []
        for j,c in enumerate(widths):
            a,p = actual[:,j,:c],ref[:,j,:c]
            q = change(p,changes,add)
            gains.append(.5*(abs(a-p).sum(1)[:,None]-abs(a[:,None]-q).sum(2)))
        context[add] = changes,np.stack(gains,axis=2)
    return context


def predict(ctx,p,mode,omit=None):
    use = ctx['valid'].copy()
    if omit is not None:
        use[:,omit] = False
    add = mode=='additive'
    shifts,gains = ctx[add]
    k = use.shape[1]
    pilot = use[:,None,:]&~np.eye(k,dtype=bool)[None]
    benefit = (pilot*gains).sum(2)/pilot.sum(2).clip(1)
    width = ctx['widths']
    prior_weight = np.where(width==p.shape[1],1.,np.where((width>=4)&(p.shape[1]>=4),.5,.1))
    weight = use*(1. if mode=='uniform' else prior_weight)
    stay = weight.sum(1,keepdims=True) if mode!='no_stay' else np.zeros((len(p),1))
    if mode!='no_pilot':
        weight = weight*np.exp((benefit/.05).clip(-4,4))
    q = change(p,shifts,add)
    return (stay*p+(weight[:,:,None]*q).sum(1))/(stay+weight.sum(1,keepdims=True))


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
    ctx = source(x,h,sizes)
    match = known/known.sum(1,keepdims=True)
    ctx['match'] = match
    loss = np.zeros((*x.shape[:2],5))
    for k,mode in enumerate((*MODES[:4],'full')):
        ctx[mode] = predict(ctx,match,mode)
        for j,c in enumerate(sizes):
            p = sets.model.shares(h[:,j,:c])
            q = predict(ctx,p,mode,j)
            target = x[:,j,1:c]
            loss[:,j,k] = .5*abs(q*target.sum(1,keepdims=True)-target).sum(1)*ctx['valid'][:,j]
    ctx['aux'] = loss
    return ctx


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
    def solve(x):
        coef,g,_ = base.solve_fit(x[train],r/unit,w,.25,False,False)
        return base.project(start[held]+unit*(x[held]@coef)),g
    check,gradient = solve(design)
    predictions = []
    for mode in MODES:
        p = context['match']
        q = context.get(mode,context['full'])
        if mode=='no_pair':
            p = np.broadcast_to(uniform@p[train],p.shape)
            q = predict(context,p,mode)
        if mode=='direct':
            predictions.append(q[held])
            continue
        extra = np.concatenate([prior.prior.block(t,.25,train,uniform) for t in (q-p,p-start)],axis=2)
        if mode=='shifted':
            extra[train] = np.roll(extra[train],1,axis=0)
        forecast,g = solve(np.concatenate([design,extra],axis=2))
        predictions.append(forecast)
        gradient = max(gradient,g)
    return np.stack(predictions)*m[held,None],check*m[held,None],gradient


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
    compounds = prior.prior.CORE+list(sets.model.LAYOUT[site])
    prediction = np.full((len(NAMES),len(d),6),np.nan)
    for i,person in enumerate(np.unique(d)):
        held = d==person
        masked = y.copy()
        masked[held] = np.nan
        prediction[:,held],check,gradient = fit(held,d,nested[i],outer,masked,context)
        series.append((gradient,abs(check-anchor[held]).max()))
    gradient,delta = np.max(series,axis=0)
    require(delta<1.e-11 and len(series)==latest['donors'] and prediction.min()>=0 and
            abs(prediction.sum(2)-anchor.sum(1)).max()<1.e-12,'Invalid conditional profiles')
    file = root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=prediction,aux=context["aux"],valid=context["valid"],compounds=compounds,rows=rows,roster=roster)
    return dict(file=digest(file),roster=roster,donors=len(series),rows=len(d),
                gradient=gradient,old_gap=delta)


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
        json.dump(dict(plan=PLAN,code=code,study=969,previous=pools.PARENT,methods=NAMES,sites=sites),
                  out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
