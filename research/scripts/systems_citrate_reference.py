"""911. Propagate a paired spectrum through ordered precursor-count transitions."""
from pathlib import Path
import json
import sys
import numpy as np
from scripts import systems_citrate_pools as pools
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

sets,base = pools.sets,pools.base
PLAN = 'f191ef1e99f6a9ababb2e61fdaab1e8cf94b207aa7da4783973828c501f933a5'
PROTO = 'docs/systems_citrate_reference_plan.md'
CODE = ('scripts/systems_citrate_reference.py','tests/test_systems_citrate_reference.py',*pools.CODE)
MODES = ['redraw4','redraw2','both','reverse','total','shifted','direct','full']
NAMES = ['reference911/'+x for x in MODES[:-1]]+['reference911']
COUNT = np.add.outer(np.arange(5),np.arange(3))


def spectrum(joint):
    return np.bincount(COUNT.ravel(),weights=joint.ravel(),minlength=7)


def condition(prior,observed):
    # Allocate each measured total over the compatible precursor counts.
    table = np.zeros_like(prior)
    for k,mass in enumerate(observed):
        mask = COUNT==k
        row = prior[mask]
        if row.sum()==0:
            row = np.ones_like(row)
        table[mask] = mass*row/row.sum()
    np.testing.assert_allclose(spectrum(table),observed,atol=1.e-13,rtol=0.)
    return table


def transition(p,t,reverse=False):
    """Row-stochastic conditional law from the overlaps of two sets of intervals."""
    v = t[::-1] if reverse else t
    a = np.r_[0.,np.cumsum(p)]
    b = np.r_[0.,np.cumsum(v)]
    right = np.minimum(a[1:,None],b[None,1:])
    left = np.maximum(a[:-1,None],b[None,:-1])
    overlap = np.maximum(0.,right-left)
    total = overlap.sum(1,keepdims=True)
    matrix = np.divide(overlap,total,out=np.tile(v,(len(p),1)),where=total>0.)
    out = matrix[:,::-1] if reverse else matrix
    np.testing.assert_allclose(p@out,t,rtol=0.,atol=1.e-12)
    return out


def transfers(ref,tumor,observed):
    table = condition(ref,observed)
    a,b = ref.sum(1),ref.sum(0)
    x,y = tumor.sum(1),tumor.sum(0)
    first,second = transition(a,x),transition(b,y)
    np.testing.assert_allclose(first.T@ref@second,tumor,rtol=0.,atol=1.e-12)
    draw_a,draw_b = np.tile(x,(5,1)),np.tile(y,(3,1))
    return dict(full=spectrum(first.T@table@second),
                redraw4=spectrum(draw_a.T@table@second),
                redraw2=spectrum(first.T@table@draw_b),
                both=spectrum(draw_a.T@table@draw_b),
                reverse=spectrum(transition(a,x,True).T@table@transition(b,y,True)),
                total=observed@transition(spectrum(ref),spectrum(tumor)))


def contexts(full,widths,ncol):
    raw = full[:,:ncol]
    ref = raw-full[:,ncol:2*ncol]
    require(ref.min()>=-1.e-12 and ref.max()<=1.+1.e-12,'Bad companion profile')
    ref = ref.clip(0.,1.)
    known = np.column_stack([ref[:,9],full[:,2*ncol:2*ncol+6]])
    np.testing.assert_allclose(known.sum(1),1.,atol=1.e-10,rtol=0.)
    tumor,_ = pools.profiles(raw,widths,True)
    companion,_ = pools.profiles(ref,widths,True)
    series = [transfers(r,t,k) for r,t,k in zip(companion,tumor,known,strict=True)]
    profiles = {}
    fallback = 0
    for key in series[0]:
        p = np.stack([s[key] for s in series])
        np.testing.assert_allclose(p.sum(1),1.,atol=1.e-10,rtol=0.)
        require(p.min()>=0.,'Negative count')
        p = p[:,1:]
        for j in np.flatnonzero(p.sum(1)<=1.e-14):
            p[j] = spectrum(tumor[j])[1:]
            fallback += 1
        profiles[key] = p/p.sum(1,keepdims=True)
    movement = .5*abs(profiles['full']-profiles['both']).sum(1).mean()
    return profiles,dict(fallback=fallback,mean_shift=movement)


def fit(held,d,nested,outer,y,context):
    train = ~held
    require(held.dtype==bool and np.unique(d[held]).size==1 and
            not np.intersect1d(d[held],d[train]).size and np.isnan(nested[held]).all() and
            np.isnan(y[held]).all() and np.isfinite(y[train]).all(),'Invalid held fold')
    bank = np.where(held[:,None,None],outer,nested)
    m = bank[:,0].sum(1)
    require(m.min()>0 and bank.min()>=0 and np.isfinite(bank).all(),'Invalid bank')
    np.testing.assert_allclose(y[train].sum(1),m[train],atol=1.e-10,rtol=0.)
    _,index,count = np.unique(d[train],return_inverse=True,return_counts=True)
    uniform = 1./(count[index]*len(count))
    w = uniform*m[train]
    w /= w.sum()
    anchor = base.choice(bank[train],d[train],y[train])
    profiles = bank/m[:,None,None]
    start = np.einsum('ijk,j->ik',profiles,anchor)
    r = y[train]/m[train,None]-start[train]
    # Rebuild the 543 adjustment inside each fold, including its training fits.
    unit = max(1.e-6,np.sqrt(uniform@(r*r).mean(1)))
    delta = profiles-profiles.mean(1,keepdims=True)
    norm = max(1.e-6,np.sqrt(uniform@(delta[train]**2).sum((1,2))))
    design = base.design(np.column_stack([delta.reshape(len(y),-1)/norm,np.full(len(y),.5)]),'diagonal')
    coef,gradient,_ = base.solve_fit(design[train],r/unit,w,.25,False,False)
    corrected = base.project(start[held]+unit*(design[held]@coef))
    forecasts = []
    for mode in MODES:
        if mode=='direct':
            forecasts.append(context['full'][held])
            continue
        field = context.get(mode,context['full'])-start
        z = field/max(1.e-6,np.sqrt(uniform@(field[train]**2).sum(1)))
        block = np.concatenate([.5*(z@base.H)[:,:,None],.2*z[:,None,:]*base.H],axis=2)
        if mode=='shifted':
            block[train] = np.roll(block[train],1,axis=0)
        x = np.concatenate([design,block],axis=2)
        b,g,gap = base.solve_fit(x[train],r/unit,w,.25,False,mode=='full')
        gradient = max(gradient,g)
        forecasts.append(base.project(start[held]+unit*(x[held]@b)))
    return np.stack(forecasts)*m[held,None],m[held,None]*corrected,(gradient,gap)


PARENT = pools.PARENT


def panel(root,site,latest,prev):
    d,y,rows,designs = sets.aligned(root,site,latest)
    full = designs[tuple(prev['measurements'])]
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
    widths = [v[1] for v in sets.model.LAYOUT[site].values()]
    context,stats = contexts(full,widths,31+sum(2*w-1 for w in widths))
    series = []
    prediction = np.full((len(NAMES),len(d),6),np.nan)
    for i,person in enumerate(np.unique(d)):
        held = d==person
        masked = y.copy()
        masked[held] = np.nan
        prediction[:,held],check,report = fit(held,d,nested[i],outer,masked,context)
        series.append((*report,abs(check-anchor[held]).max()))
    gradient,solver,delta = np.max(series,axis=0)
    require(delta<1.e-11 and len(series)==latest['donors'] and prediction.min()>=0 and
            abs(prediction.sum(2)-anchor.sum(1)).max()<1.e-12,'Invalid conditional profiles')
    file = root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=prediction,rows=rows,roster=roster)
    return dict(file=digest(file),roster=roster,donors=len(series),rows=len(d),
                gradient=gradient,solver_gap=solver,old_gap=delta,**stats)


def issue(root):
    code = {k:digest(REPO/k) for k in CODE}
    require(__debug__ and digest(REPO/PROTO)==PLAN and
            {line[66:]:line[:64] for line in (root/'program.sha256').read_text().splitlines()}==
            {**code,PROTO:PLAN},'Invalid program')
    earlier = sets.record(root.parent/sets.FOLDER/'issued.json',sets.PREV)
    prev = sets.record(root.parent/'2026-12-19-systems-citrate-subsets'/'issued.json',PARENT)
    sites = {}
    for site in SITES:
        sites[site] = panel(root,site,earlier['sites'][site],prev['sites'][site])
        print(site,sites[site]['solver_gap'],sites[site]['old_gap'],flush=True)
    path = root/'issued.json'
    with path.open('x') as out:
        json.dump(dict(plan=PLAN,code=code,study=911,previous=PARENT,methods=NAMES,sites=sites),
                  out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
