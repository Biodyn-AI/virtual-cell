"""Study 892. Predict paired isotope residuals with a multi-output carbon kernel."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.linalg import solve

from scripts import systems_citrate_subsets as sets
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

base = sets.model.base
PLAN = 'd80ab3ea1ec31811b3e001efb74110583b6462c301634585ad9d907cab97723e'
PROTO = 'docs/repeat_systems_citrate_tangent_plan.md'
CODE = ('scripts/systems_citrate_tangent.py','tests/test_systems_citrate_tangent.py',*sets.CODE,
        'scripts/systems_citrate_joint_test.py','scripts/systems_citrate_joint_resampling.py')
PARENT = '962a5b2103dc89c6c39efaccc2210c505f0a1ec59e98f8ecd56f47f3e85ee073'
NAMES = ['tangent892/'+k for k in ('isotropic','physical','shift','constant','no543','ridge')]+['tangent892']


def derivative(a,b):
    """Jacobian of the six conditional shares under log tilts of positive inputs."""
    joint = a[:,:,None]*b[:,None,:]
    # The unnormalized derivative for a category is the mass passing through it.
    # Per-pool normalization cancels when conditioning on positive label count.
    total = np.zeros((len(a),6))
    flow = np.zeros((len(a),6,6))
    for j in range(3):
        for k in range(5):
            if j+k==0:
                continue
            h = j+k-1
            total[:,h] += joint[:,j,k]
            if j:
                flow[:,h,j-1] += joint[:,j,k]
            if k:
                flow[:,h,k+1] += joint[:,j,k]
    mass = total.sum(1,keepdims=True)
    safe = np.where(mass>0,mass,1.)
    return (flow-(total/safe)[:,:,None]*flow.sum(1,keepdims=True))/safe[:,:,None]


def slopes(x):
    # 886 starts the full design with x, glutamate, pyruvate and aspartate.
    p = sets.model.combine(x[:,:4],x[:,16:20])
    b = sets.model.combine(x[:,4:9],x[:,20:25])
    a = np.column_stack([p[:,0]+p[:,1]/3,2*(p[:,1]+p[:,2])/3,p[:,3]+p[:,2]/3])
    np.testing.assert_allclose(a.sum(1),1.,rtol=0.,atol=1.e-10)
    np.testing.assert_allclose(b.sum(1),1.,rtol=0.,atol=1.e-10)
    return derivative(a,b)


def kernel(k,d,train,r,w,share,scale,verify=False):
    """Solve block ridge in observation space, with one six-row block per tumor."""
    physical = np.einsum('iam,jbm->iajb',d,d[train],optimize=True)
    blocks = share*physical+(1.-share)*scale*base.H[None,:,None,:]
    matrix = (k[:,None,train,None]*blocks).reshape(len(d)*6,-1)
    fit = np.repeat(train,6)
    system = matrix[fit]+np.diag(np.repeat(.04/w,6))
    coef = solve(system,r.ravel(),assume_a='pos')
    adjustment = matrix[~fit]@coef
    gap = 0.
    if verify:
        alt = np.linalg.solve(system,r.ravel())
        gap = abs(matrix[~fit]@alt-adjustment).max()
        require(gap<1.e-10,'Block solver mismatch')
    return adjustment.reshape(-1,6),gap


def fit(held,d,nested,outer,y,visible):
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
    corrected = base.project(start+unit*(design@coef))
    target = y[train]/m[train,None]-corrected[train]
    slope = slopes(visible)
    features = np.column_stack([visible,profiles.reshape(len(d),-1),start,slope.reshape(len(d),-1)])
    mu = w@features[train]
    std = np.maximum(1.e-6,np.sqrt(w@((features[train]-mu)**2)))
    z = np.clip((features-mu)/std,-5.,5.)
    k = 1.+z@z.T/z.shape[1]
    slope /= max(1.e-6,np.sqrt(w@(slope[train]**2).sum((1,2))))
    forecasts = []
    for mode in NAMES:
        change = slope.copy()
        if mode.endswith('/shift'):
            change[train] = np.roll(change[train],1,axis=0)
        share = {'tangent892/physical':1.,'tangent892/isotropic':0.,'tangent892/ridge':0.}.get(mode,.75)
        inputs = np.ones_like(k) if mode.endswith('/constant') else k
        initial,response = (start,r) if mode.endswith('/no543') else (corrected,target)
        drift,gap = kernel(inputs,change,train,response,w,share,1. if mode.endswith('/ridge') else .2,
                           mode==NAMES[-1])
        forecasts.append(m[held,None]*base.project(initial[held]+drift))
    return np.stack(forecasts),m[held,None]*corrected[held],(float(gradient),float(gap))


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
    series = []
    prediction = np.full((len(NAMES),len(d),6),np.nan)
    for i,person in enumerate(np.unique(d)):
        held = d==person
        masked = y.copy()
        masked[held] = np.nan
        prediction[:,held],check,report = fit(held,d,nested[i],outer,masked,full)
        series.append((*report,abs(check-anchor[held]).max()))
    gradient,solver,delta = np.max(series,axis=0)
    require(delta<1.e-11 and len(series)==latest['donors'] and prediction.min()>=0 and
            abs(prediction.sum(2)-anchor.sum(1)).max()<1.e-12,'Invalid conditional profiles')
    file = root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=prediction,rows=rows,roster=roster)
    return dict(file=digest(file),roster=roster,donors=len(series),rows=len(d),
                gradient=gradient,solver_gap=solver,old_gap=delta)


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
        json.dump(dict(plan=PLAN,code=code,study=892,previous=PARENT,methods=NAMES,sites=sites),
                  out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
