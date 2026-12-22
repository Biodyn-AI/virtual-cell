"""967. Learn how changes in conditional count moments transfer between compounds."""
from pathlib import Path
import json
import sys
import numpy as np

from scripts import systems_citrate_generator as prior
from scripts import systems_citrate_pools as pools
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

sets,base = prior.sets,prior.base
PLAN = 'e192e87238003c9985c3292532a9485e8e996c1ff63b8edecff8fcaae2e3eb6d'
PROTO = 'docs/systems_citrate_cumulants_plan.md'
CODE = ('scripts/systems_citrate_cumulants.py','scripts/systems_citrate_cumulants_score.py',
        'tests/test_systems_citrate_cumulants.py',*prior.CODE)

MODES = ('first','pooled','ordinary','no_dispersion','no_pair','shifted','direct','full')
NAMES = ['cumulants967/'+s for s in MODES[:-1]]+['cumulants967']


def companions(x,h,widths):
    """Tumor minus matched reference, with n excess positions after conditioning."""
    n = np.asarray(widths)-2
    require((n>=2).all() and (n<=4).all(),'Invalid count support')
    i = np.arange(x.shape[-1]-1)
    def moments(a):
        mass = a[:,:,1:].sum(2)
        m = (a[:,:,1:]@i)/np.where(mass>0,mass,1.)
        b = (a[:,:,1:]@(i*(i-1)/2))/np.where(mass>0,mass,1.)
        return mass,np.stack([m/n,(b-.5*m*m)/n,b/(n*(n-1)/2)],axis=2)
    xm,xc = moments(x)
    hm,hc = moments(h)
    return dict(n=n,valid=(xm>0)&(hm>0),dm=xm-hm,change=xc-hc)


def propose(ctx,p,mode,omit=None):
    """Scatter is computed around the coordinate median, including disagreements."""
    n = p.shape[1]-1
    keep = ctx['valid'].copy()
    if omit is not None:
        keep[:,omit] = False
    if mode!='pooled':
        keep &= (ctx['n']==2)==(n==2)
    c = ctx['change']
    u,v = n*c[:,:,0],n*c[:,:,1]
    m = p@np.arange(n+1)
    second = (v+m[:,None]*u+.5*u*u)/(n*(n-1)/2)
    values = np.stack([c[:,:,0],c[:,:,2] if mode=='ordinary' else second,ctx['dm']],axis=2)
    # A missing peer group supplies exactly zero changes and scatter.
    values[~keep.any(1),0] = 0.
    keep[~keep.any(1),0] = True
    center = np.nanmedian(np.where(keep[:,:,None],values,np.nan),axis=1)
    delta = (values-center[:,None])*keep[:,:,None]
    scatter = delta.transpose(0,2,1)@delta/keep.sum(1)[:,None,None]
    return center[:,:2],scatter[:,:2,:2],center[:,2]/(1.+scatter[:,2,2]/.02)


def adjust(start,p,D,S,mode):
    """Apply a regularized gain to each proposed moment separately."""
    n = p.shape[1]-1
    i = np.arange(n+1)
    F = np.column_stack([i/n,i*(i-1)/(n*(n-1))])
    if mode=='first':
        F,D,S = F[:,:1],D[:,:1],S[:,:1,:1]
    if mode=='no_dispersion':
        S = np.zeros_like(S)
    s = .99*start+.01/(n+1)
    BF = s[:,:,None]*(F-(s@F)[:,None])
    gain = BF@np.linalg.inv(F.T@BF+S+.01*np.eye(F.shape[1]))
    terms = gain*(D+(p-start)@F)[:,None]
    z = start+terms.sum(2)
    order = np.sort(z,axis=1)[:,::-1]
    threshold = ((order.cumsum(1)-1)/np.arange(1,n+2)).max(1)
    return np.maximum(z-threshold[:,None],0.),terms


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
    ctx = companions(x,h,sizes)
    require(ctx['valid'].sum(1).min()>=2,'Too few paired compounds')
    match = known/known.sum(1,keepdims=True)
    ctx['match'] = match
    for mode in ('full','ordinary','pooled'):
        ctx[mode] = propose(ctx,match,mode)[:2]
    # The masked auxiliary comparison never uses the tumor's hidden mass as an input.
    loss = np.zeros((*x.shape[:2],5))
    for j,c in enumerate(sizes):
        p = sets.model.shares(h[:,j,:c])
        for k,mode in enumerate((*MODES[:4],'full')):
            D,S,dm = propose(ctx,p,mode,j)
            q,_ = adjust(p,p,D,S,mode)
            mass = (h[:,j,1:].sum(1)+dm).clip(0.,1.)
            forecast = np.column_stack([1.-mass,mass[:,None]*q])
            loss[:,j,k] = .5*abs(forecast-x[:,j,:c]).sum(1)*ctx['valid'][:,j]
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
        D,S = context[mode if mode in ('pooled','ordinary') else 'full']
        if mode=='no_pair':
            p = np.broadcast_to(uniform@p[train],p.shape)
            D,S,_ = propose(context,p,mode)
        q,terms = adjust(start,p,D,S,mode)
        if mode=='direct':
            predictions.append(q[held])
            continue
        extra = np.concatenate([prior.block(t,.35,train,uniform) for t in terms.transpose(2,0,1)],axis=2)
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
    compounds = prior.CORE+list(sets.model.LAYOUT[site])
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
        json.dump(dict(plan=PLAN,code=code,study=967,previous=pools.PARENT,methods=NAMES,sites=sites),
                  out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
