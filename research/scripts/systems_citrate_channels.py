"""950. Transfer shape evidence along one- and two-label citrate edges."""
from pathlib import Path
import json
import sys
import numpy as np

from scripts import systems_citrate_anchor as prior
from scripts import systems_citrate_pools as pools
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

sets,base = prior.sets,prior.base
PLAN = '52590181d8417e3a38f3f40a656740c732bedfe79ea234bf581772f22d5a6671'
PROTO = 'docs/systems_citrate_channels_plan.md'
CODE = ('scripts/systems_citrate_channels.py','scripts/systems_citrate_channels_score.py',
        'tests/test_systems_citrate_channels.py',*prior.CODE)
MODES = ('unlabeled','no_five','no_three','no_pair','adjacent','shared','shifted','full')
NAMES = ['channels950/'+s for s in MODES[:-1]]+['channels950']
LEFT = np.r_[0:5,0:4]
RIGHT = np.r_[1:6,2:6]
INCIDENCE = (np.eye(6)[RIGHT]-np.eye(6)[LEFT]).T


def estimate(u,v):
    """Fit the positive-count mixture, then undo conditioning on a positive label."""
    require(u.shape==(len(v),4) and v.shape==(len(u),5) and min(v.min(),u.min())>=0,
            'Invalid three- or four-carbon profile')
    for x in (u,v):
        np.testing.assert_allclose(x.sum(1),1.,atol=1.e-10,rtol=0.)
    left = np.pad(sets.model.shares(u),((0,0),(0,1)))
    line = u-left
    length = (line*line).sum(1)
    mass = u[:,1:].sum(1)
    dot = (line*(sets.model.shares(v)-left)).sum(1)
    live = (mass>0)&(v[:,1:].sum(1)>0)&(length>1.e-12)
    b = np.divide(dot,length,out=np.zeros(len(u)),where=live).clip(0,1)
    p = b*mass/(1.-b+b*mass)
    require(p.min()>=0 and p.max()<=1,'Invalid extension probability')
    return p


def extend(x,p):
    return np.pad(x*(1.-p[:,None]),((0,0),(0,1)))+np.pad(x*p[:,None],((0,0),(1,0)))


def routes(u,g,a,b,p):
    """Return conditional six-channel predictions and per-route reliability."""
    def add_two(x):
        law = np.zeros((len(a),7))
        for j in range(3):
            law[:,j:j+5] += a[:,j,None]*x
        return law
    out = []
    for law,available in [(extend(g,p),g[:,1:].sum(1)>0),
                          (add_two(extend(u,p)),u[:,1:].sum(1)>0),
                          (add_two(b),True)]:
        np.testing.assert_allclose(law.sum(1),1.,atol=1.e-10,rtol=0.)
        require(law.min()>=0,'Negative probability')
        heavy = law[:,1:].sum(1)
        out.append((sets.model.shares(law),available*heavy/(heavy+.02)))
    return out


def odds(profile):
    logged = np.log(profile+.01)
    return logged[:,RIGHT]-logged[:,LEFT]


def contexts(full,widths,ncol):
    visible = full[:,:ncol]
    ref = visible-full[:,ncol:2*ncol]
    require(ref.min()>=-1.e-12 and ref.max()<=1.+1.e-12,'Invalid companion tissue')
    raw = np.vstack([visible,ref.clip(0.,1.)])
    known = full[:,2*ncol:2*ncol+6]
    mass = known.sum(1,keepdims=True)
    require(mass.min()>0 and known.min()>=0,'Invalid measured companion')
    np.testing.assert_allclose(1.-ref[:,9:10],mass,atol=1.e-10,rtol=0.)
    combine = sets.model.combine
    def aggregate(x):
        extras = np.zeros_like(x)
        pos = 31
        for width in widths:
            if width==x.shape[1]:
                y = raw[:,pos:pos+width]
                extras += y*(y[:,1:].sum(1)>0)[:,None]
            pos += width
        extras[extras.sum(1)==0,0] = 1.
        return combine(x,extras/extras.sum(1,keepdims=True),weight=.25)
    u = aggregate(combine(raw[:,:4],raw[:,16:20]))
    v = aggregate(combine(raw[:,4:9],raw[:,20:25]))
    joint,g = pools.profiles(raw,widths,True)
    p = estimate(u,v)
    context = {}
    for key,prop in [('full',p),('unlabeled',np.zeros_like(p))]:
        paths = []
        for shape,reliability in routes(u,g,joint.sum(1),joint.sum(2),prop):
            tumor,reference = np.split(odds(shape),2)
            observed,matched = np.split(reliability,2)
            extra = (odds(known/mass)-reference)*matched[:,None]*mass/(mass+.02)
            paths.append((tumor,extra,observed))
        context[key] = paths
    return context,p.reshape(2,-1)


def flow(start,discrepancy,confidence):
    magnitude = confidence[:,None]*(start[:,LEFT]+start[:,RIGHT])*np.tanh(.5*discrepancy)
    return magnitude[:,None]*INCIDENCE


def block(edge,train,uniform,mode):
    """Use one nine-edge training scale even in the adjacent-only control."""
    scale = np.sqrt(uniform@(edge[train]**2).sum((1,2)))
    z = edge/max(1.e-6,scale)
    if mode=='adjacent':
        z = z[:,:,:5]
    shared = [z[:,:,:5].sum(2,keepdims=True)]
    if mode!='adjacent':
        shared.append(z[:,:,5:].sum(2,keepdims=True))
    output = .25*np.concatenate(shared,axis=2)
    if mode!='shared':
        output = np.concatenate([output,.20*z],axis=2)
    if mode=='shifted':
        output[train] = np.roll(output[train],1,axis=0)
    return output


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
        extra = []
        for i,(target,offset,confidence) in enumerate(context.get(mode,context['full'])):
            if (mode=='no_five' and i==0) or (mode=='no_three' and i==1):
                continue
            original = target-odds(start)
            for discrepancy in ([original] if mode=='no_pair' else [original,original+offset]):
                edge = flow(start,discrepancy,confidence)
                extra.append(block(edge,train,uniform,mode))
        forecast,g = solve(np.concatenate([design,*extra],axis=2))
        predictions.append(forecast)
        gradient = max(gradient,g)
    return np.stack(predictions)*m[held,None],check*m[held,None],gradient


def panel(root,site,latest,prev):
    d,y,rows,designs = sets.aligned(root,site,latest)
    full = designs[tuple(prev['measurements'])]
    widths = [v[1] for v in sets.model.LAYOUT[site].values()]
    context,p = contexts(full,widths,31+sum(2*w-1 for w in widths))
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
        np.savez(f,names=NAMES,pred=prediction,p=p,rows=rows,roster=roster)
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
        json.dump(dict(plan=PLAN,code=code,study=950,previous=pools.PARENT,methods=NAMES,sites=sites),
                  out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
