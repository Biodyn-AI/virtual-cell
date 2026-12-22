"""955. Learn a count transition from matched non-citrate profiles."""
from functools import lru_cache
from itertools import product
from scipy.linalg import expm
from scipy.special import softmax
from pathlib import Path
import json
import sys
import numpy as np

from scripts import systems_citrate_channels as prior
from scripts import systems_citrate_pools as pools
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

sets,base = prior.sets,prior.base
PLAN = 'b0f7154bfb2dc46246e0edb5aafe18bd3e2252c5e6ed2b99c8d7a50f5d6ff535'
PROTO = 'docs/systems_citrate_generator_plan.md'
CODE = ('scripts/systems_citrate_generator.py','scripts/systems_citrate_generator_score.py',
        'tests/test_systems_citrate_generator.py',*prior.CODE)

MODES = ('single','pooled','no_reliability','no_pair','identity','shifted','direct','full')
NAMES = ['generator955/'+s for s in MODES[:-1]]+['generator955']
GAIN,LOSS = (0.,.005,.025,.10),(0.,.05,.25,.80)
GRID = np.array(list(product(GAIN,LOSS,GAIN,LOSS)))
CORE = ['lactate','malate','glutamate','pyruvate','aspartate','glutamine']


@lru_cache(maxsize=1)
def kernels():
    mats = {}
    a,b,u,v = GRID.T
    for c in range(3,7):
        rates = np.zeros((len(GRID),c+1,c+1))
        for j in range(c+1):
            free = c-j
            if free:
                rates[:,j,j+1] = free*a
            if j:
                rates[:,j,j-1] = j*b
            if free>=2:
                rates[:,j,j+2] = free*(free-1)*u/(2*(c-1))
            if j>=2:
                rates[:,j,j-2] = j*(j-1)*v/(2*(c-1))
            rates[:,j,j] = -rates[:,j].sum(1)
        p = expm(rates)
        require(p.min()>=0,'Negative transition')
        np.testing.assert_array_equal(p[0],np.eye(c+1))
        np.testing.assert_allclose(p.sum(2),1.,rtol=0.,atol=1.e-12)
        mats[c] = p
    return mats


def masked(costs,valid):
    """Last slot uses all other compounds for the distinct citrate task."""
    k = valid.shape[1]
    mask = (1.-np.eye(k+1,k))*valid[:,None,:]
    count = mask.sum(2,keepdims=True)
    require(count.min()>=1,'Too few paired compounds')
    return (mask@costs)/count


def contexts(full,widths,ncol):
    visible = full[:,:ncol]
    ref = visible-full[:,ncol:2*ncol]
    require(ref.min()>=-1.e-12 and ref.max()<=1.+1.e-12,'Invalid companion tissue')
    known = full[:,2*ncol:2*ncol+6]
    require(known.min()>=0 and known.sum(1).min()>0,'Missing citrate reference')
    np.testing.assert_allclose(known.sum(1),1.-ref[:,9],atol=1.e-10,rtol=0.)
    match = np.column_stack([ref[:,9],known])
    sizes = [4,5,6,4,5,6,*widths]
    x = np.zeros((len(full),len(sizes),6))
    h = np.zeros_like(x)
    candidates = np.zeros((*x.shape[:2],len(GRID),6))
    for j,c in enumerate(sizes):
        pos = sum(sizes[:j])+int(j>=2)
        x[:,j,:c] = visible[:,pos:pos+c]
        h[:,j,:c] = ref[:,pos:pos+c].clip(0,1)
        candidates[:,j,:,:c] = np.einsum('ni,kij->nkj',h[:,j,:c],kernels()[c-1])
    valid = (x[:,:,1:].sum(2)>0)&(h[:,:,1:].sum(2)>0)
    cost = masked(.5*abs(candidates-x[:,:,None,:]).sum(3),valid)
    ctx = dict(valid=valid,x=x,h=h,candidates=candidates,cost=cost,match=match)
    for name in ('full','identity','single'):
        ctx[name] = transfer(ctx,name)
    return ctx


def transfer(ctx,mode,train=None,uniform=None):
    logits = -ctx['cost']/.0125
    if mode=='pooled':
        logits = np.einsum('n,njk->jk',uniform,logits[train])[None]
    elif mode=='single':
        logits[:,:,(GRID[:,2:]>0).any(1)] = -np.inf
    elif mode=='identity':
        logits[:,:,1:] = -np.inf
    weights = softmax(logits,axis=2)
    transition = np.einsum('nk,kij->nij',weights[:,-1],kernels()[6])
    ref = ctx['match']
    forecast = np.einsum('ni,nij->nj',ref,transition)
    q = sets.model.shares(forecast)
    pred = np.einsum('njk,njkc->njc',weights[:,:-1],ctx['candidates'])
    valid = ctx['valid']
    loss = .5*abs(pred-ctx['x']).sum(2)*valid
    def parity(error):
        norm = valid/valid.sum(1,keepdims=True)
        return np.tile(np.column_stack([(norm*error[:,:,j::2].sum(2)).sum(1) for j in (1,2)]),3)
    residual = ctx['x']-pred
    a,b = parity(abs(ctx['x']-ctx['h'])),parity(abs(residual))
    return q,(a-b)/(a+b+.02),parity(residual),loss,transition


def block(term,scale,train,uniform):
    z = term@base.H
    z *= scale/max(1.e-6,np.sqrt(uniform@(z[train]**2).sum(1)))
    return np.concatenate([z[:,:,None],.5*z[:,None,:]*base.H],axis=2)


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
    modes = {k:context[k] for k in ('full','identity','single')}
    modes['pooled'] = transfer(context,'pooled',train,uniform)
    predictions = []
    for mode in MODES:
        q,reliability,bias,_,transition = modes.get(mode,modes['full'])
        if mode=='direct':
            predictions.append(q[held])
            continue
        if mode=='no_pair':
            ref = uniform@context['match'][train]
            q = sets.model.shares(np.einsum('i,nij->nj',ref,transition))
        fields = [block(q-start,.30,train,uniform)]
        if mode!='no_reliability':
            fields += [block(z,.15,train,uniform) for z in [(q-start)*reliability,start*bias]]
        extra = np.concatenate(fields,axis=2)
        if mode=='shifted':
            extra[train] = np.roll(extra[train],1,axis=0)
        forecast,g = solve(np.concatenate([design,extra],axis=2))
        predictions.append(forecast)
        gradient = max(gradient,g)
    aux = np.stack([modes[k][3][held] for k in ('identity','pooled','single','full')],axis=2)
    return np.stack(predictions)*m[held,None],check*m[held,None],gradient,aux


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
    aux = np.zeros((len(d),len(compounds),4))
    prediction = np.full((len(NAMES),len(d),6),np.nan)
    for i,person in enumerate(np.unique(d)):
        held = d==person
        masked = y.copy()
        masked[held] = np.nan
        prediction[:,held],check,gradient,aux[held] = fit(held,d,nested[i],outer,masked,context)
        series.append((gradient,abs(check-anchor[held]).max()))
    gradient,delta = np.max(series,axis=0)
    require(delta<1.e-11 and len(series)==latest['donors'] and prediction.min()>=0 and
            abs(prediction.sum(2)-anchor.sum(1)).max()<1.e-12,'Invalid conditional profiles')
    file = root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=prediction,aux=aux,valid=context["valid"],compounds=compounds,rows=rows,roster=roster)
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
        json.dump(dict(plan=PLAN,code=code,study=955,previous=pools.PARENT,methods=NAMES,sites=sites),
                  out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
