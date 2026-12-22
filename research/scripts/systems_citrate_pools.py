"""901. Infer positive precursor-count probabilities under soft isotopic constraints."""
from pathlib import Path
import json
import sys
import numpy as np
from scripts import systems_citrate_tangent as earlier
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

sets,base = earlier.sets,earlier.base
carbon = sets.model.older.carbon
PLAN = 'd5f31ca2fff68cc692d41a46022979af0899c6a3c70b2b80cc447a164c2aeab5'
PROTO = 'docs/systems_citrate_pools_plan.md'
CODE = ('scripts/systems_citrate_pools.py','tests/test_systems_citrate_pools.py',*earlier.CODE)
MODES = ['independent','opposite','no_product','no_pair','no_margins','uniform','no_extra','shifted','direct','full']
NAMES = ['pools901/'+x for x in MODES[:-1]]+['pools901']

# Enumerate positive counts in row-major order, with (0,0) removed.
B,A = np.unravel_index(np.arange(1,15),(5,3))
MARGINS = np.column_stack([np.eye(5)[B],np.eye(3)[A]]).T
SPECTRUM = np.eye(6)[A+B-1].T
SURVIVE = {}
for positions,lost in [(4,B/4.),(6,(A+B)/6.)]:
    SURVIVE[positions] = (np.eye(7)[A+B-1].T*lost+np.eye(7)[A+B].T*(1.-lost))[:6]


def coupled(q,reference,rho):
    """Match both marginals exactly before conditioning on a positive label count."""
    def pools(p,r):
        delta = np.divide(p-r,p+r,out=np.zeros_like(p),where=p+r>0.)
        return .5*(delta-(p*delta).sum(1,keepdims=True))
    a,b = q.sum(2),q.sum(1)
    u = pools(a,reference.sum(2))
    v = pools(b,reference.sum(1))
    # Literal mixture of corresponding and oppositely paired pools.
    direct = np.zeros_like(q)
    for sign in (-1.,1.):
        direct += .5*(a*(1.+sign*u))[:,:,None]*(b*(1.+rho*sign*v))[:,None,:]
    estimate = q*(1.+rho*u[:,:,None]*v[:,None,:])
    np.testing.assert_allclose(estimate,direct,rtol=0.,atol=1.e-12)
    require(estimate.min()>=0,'Negative joint')
    return estimate


def measurement(q,g,mode):
    f = SURVIVE[6 if mode=='uniform' else 4][1:]
    m = g[1:].sum()
    penalty = 0. if mode=='no_product' else 12.*m/(m+.02)
    shape = g[1:]/m if m>0. else np.zeros(5)
    product = f-shape[:,None]*f.sum(0)[None,:]
    margins = (0. if mode=='no_margins' else np.sqrt(5.))*MARGINS
    return np.vstack([margins,np.sqrt(penalty)*product]),np.r_[margins@q,np.zeros(5)]


def dual(u,logq,a,b):
    v = logq+a.T@u
    scale = v.max()
    exp = np.exp(v-scale)
    w = exp/exp.sum()
    mean = a@w
    obj = scale+np.log(exp.sum())-b@u+.5*u@u
    h = np.eye(len(u))+(a*w)@a.T-np.outer(mean,mean)
    return obj,mean-b+u,h,w


def adjust(q,g,mode):
    """Solve in the exponential family on the nonzero support of the prior."""
    matrix,b = measurement(q,g,mode)
    support = q>0
    a = matrix[:,support]
    logq = np.log(q[support])
    u = np.zeros(len(b))
    for _ in range(50):
        obj,d,h,w = dual(u,logq,a,b)
        if abs(d).max()<2.e-11:
            break
        step = np.linalg.solve(h,d)
        t = 1.
        while dual(u-t*step,logq,a,b)[0] > obj-.01*t*(d@step)+1.e-14:
            t *= .5
            require(t>1.e-12,'Failed line search')
        u -= t*step
    # In the primal optimum the gradient is constant over supported categories.
    out = np.zeros_like(q)
    out[support] = w
    grad = np.log(w)-logq+a.T@(a@w-b)
    gap = max(abs(out.sum()-1.),np.ptp(grad),abs(d).max())
    require(gap<1.e-8 and np.all(out>=0),'Unverified distribution')
    return out,float(gap)



def profiles(raw,widths,extras):
    combine = sets.model.combine
    pairs = {4:combine(raw[:,:4],raw[:,16:20]),5:combine(raw[:,4:9],raw[:,20:25]),
             6:combine(raw[:,10:16],raw[:,25:31])}
    if extras:
        offsets = 31+np.cumsum([0]+widths)
        for size,current in pairs.items():
            total = np.zeros_like(current)
            for i,width in enumerate(widths):
                if size==width:
                    v = raw[:,offsets[i]:offsets[i+1]]
                    total += v*(v[:,1:].sum(1)>0.)[:,None]
            mass = total.sum(1)
            total[mass==0.,0] = 1.
            pairs[size] = combine(current,total/total.sum(1,keepdims=True),weight=.25)
    return carbon.joint(np.column_stack([pairs[4],pairs[5],raw[:,9]])),pairs[6]


def contexts(full,widths,ncol):
    # Input order and uncentered paired differences were frozen in 886.
    raw = full[:,:ncol]
    ref = raw-full[:,ncol:2*ncol]
    require(ref.min()>=-1.e-12 and ref.max()<=1.+1.e-12,'Bad companion profile')
    ref = ref.clip(0.,1.)
    known = full[:,2*ncol:2*ncol+6]
    np.testing.assert_allclose(known.sum(1),1.-ref[:,9],atol=1.e-10,rtol=0.)
    require(known.sum(1).min()>0.,'Unlabeled reference')
    share = known/known.sum(1,keepdims=True)
    inputs = {}
    gaps = []
    def infer(joint,product,mode):
        positive = joint.reshape(len(joint),15)[:,1:]
        prior = positive/positive.sum(1,keepdims=True)
        posterior = np.empty_like(prior)
        for i,row in enumerate(prior):
            posterior[i],gap = adjust(row,product[i],mode)
            gaps.append(gap)
        return prior@SPECTRUM.T,posterior@SPECTRUM.T
    for mode in ('full','independent','opposite','no_product','no_margins','uniform','no_extra'):
        joint,g = profiles(raw,widths,mode!='no_extra')
        other,h = profiles(ref,widths,mode!='no_extra')
        rho = dict(independent=0.,opposite=-1.).get(mode,1.)
        p,post = infer(coupled(joint,other,rho),g,mode)
        _,baseline = infer(other,h,mode)
        inputs[mode] = (p,post-p,share-baseline)
    delta = inputs['full'][0]-inputs['independent'][0]
    return inputs,dict(pool_gap=max(gaps),mean_pool_tv=.5*abs(delta).sum(1).mean(),
                       mean_product_tv=.5*abs(inputs['full'][1]).sum(1).mean())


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
        prior,change,pair = context.get(mode,context['full'])
        if mode=='direct':
            forecasts.append(prior[held]+change[held])
            continue
        fields = [prior-start,change]
        if mode!='no_pair':
            fields.append(pair)
        blocks = [design]
        for field in fields:
            z = field/max(1.e-6,np.sqrt(uniform@(field[train]**2).sum(1)))
            block = np.concatenate([.20*(z@base.H)[:,:,None],.08*z[:,None,:]*base.H],axis=2)
            if mode=='shifted':
                block[train] = np.roll(block[train],1,axis=0)
            blocks.append(block)
        x = np.concatenate(blocks,axis=2)
        b,g,gap = base.solve_fit(x[train],r/unit,w,.25,False,mode=='full')
        gradient = max(gradient,g)
        forecasts.append(base.project(start[held]+unit*(x[held]@b)))
    return np.stack(forecasts)*m[held,None],m[held,None]*corrected,(gradient,gap)


PARENT = earlier.PARENT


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
        json.dump(dict(plan=PLAN,code=code,study=901,previous=PARENT,methods=NAMES,sites=sites),
                  out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
