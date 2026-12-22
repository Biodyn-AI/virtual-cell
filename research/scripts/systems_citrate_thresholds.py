"""1009. Learn donor-level marginal costs of correcting grouped citrate forecasts."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.optimize import isotonic_regression
from scipy.spatial.distance import cdist

from scripts import systems_citrate_disagreement as prior
from scripts.systems_citrate_joint_parent import digest, require, REPO, SITES

sets,pools,base = prior.sets,prior.pools,prior.base
PLAN = 'a3ca1647abe7ac09daa84c1b3e254865904e620482c1bf63315f98e0a19a0fdd'
PROTO = 'docs/systems_citrate_thresholds_plan.md'
CODE = ('scripts/systems_citrate_thresholds.py','scripts/systems_citrate_thresholds_score.py',
        'tests/test_systems_citrate_thresholds.py','scripts/systems_citrate_disagreement_support.py',*prior.CODE)
MODES = ('no_deletions','constant','no_bank','individual','no_reference','no543','midpoint','full')
NAMES = ['thresholds1009/'+key for key in MODES[:-1]]+['thresholds1009']
POS = np.array([0.,.0005,.001,.002,.004,.008,.016,.032,.064,.128,.256,.512,1.])
EDGES = np.r_[-POS[:0:-1],POS]
WIDTHS = np.diff(EDGES)


def slopes(err,midpoint):
    center = (EDGES[1:]+EDGES[:-1])/2
    if midpoint:
        return np.where(err[:,:,None]<=center,1.,-1.)
    # Stable form of the exact interval-mean derivative of absolute error.
    return ((center-err[:,:,None])*2/WIDTHS).clip(-1.,1.)


def coefficients(K):
    """First row uses every training person. Each remaining row deletes one."""
    n = len(K)-1
    Q = np.linalg.inv(K[:n,:n]+np.eye(n))
    w = K[n,:n]@Q
    deleted = w[None]-Q*(w/np.diag(Q))[:,None]
    np.fill_diagonal(deleted,0.)
    return np.vstack([w,deleted])


def monotone(raw):
    """Project every curve onto bounded nondecreasing interval slopes."""
    fitted = np.empty_like(raw)
    for x,y in zip(raw.reshape(-1,len(WIDTHS)),fitted.reshape(-1,len(WIDTHS)),strict=True):
        y[:] = isotonic_regression(x,weights=WIDTHS).x
    return fitted.clip(-1.,1.)


def envelope(curves):
    right = curves[:,:,12:].max(0)
    left = -curves[:,:,11::-1].min(0)
    return np.round(np.stack([right,left]),6)


def allocate(cost,starts):
    """Greedy marginal transfer on sorted segments, preserving every tumor's mass."""
    cap = np.stack([(1.-starts).min(0),starts.min(0)]).clip(0.,1.)
    widths = np.diff(np.minimum(POS,cap[:,:,None]),axis=2).reshape(2,-1)
    prices = cost.reshape(2,-1)
    def active(side):
        order = np.argsort(prices[side],kind='stable')
        return order[widths[side,order]>0.]
    inc,dec = active(0),active(1)
    change = np.zeros(6)
    i = j = 0
    while i<len(inc) and j<len(dec):
        a,b = inc[i],dec[j]
        if prices[0,a]+prices[1,b]>=0.:
            break
        require(a//12!=b//12,'Nonconvex cost')
        take = min(widths[0,a],widths[1,b])
        change[a//12] += take
        change[b//12] -= take
        widths[0,a] -= take
        widths[1,b] -= take
        i += int(widths[0,a]==0.)
        j += int(widths[1,b]==0.)
    require(abs(change.sum())<1.e-12 and (starts+change).min()>=-1.e-12,'Invalid transfer')
    return change


def weights(blocks,active):
    z = np.column_stack([blocks[i] for i in active])/np.sqrt(len(active))
    K = (1.+z@z.T+np.exp(-.5*cdist(z,z,'sqeuclidean')))/3.
    return coefficients(K)


def fit(held,d,nested,outer,y,z,r):
    train = ~held
    require(held.dtype==bool and np.unique(d[held]).size==1 and
            not np.intersect1d(d[held],d[train]).size and np.isnan(nested[held]).all() and
            np.isnan(y[held]).all() and np.isfinite(y[train]).all(),'Invalid held fold')
    order = np.r_[np.flatnonzero(train),np.flatnonzero(held)]
    n = train.sum()
    bank = np.concatenate([nested[train],outer[held]])
    mass = bank[:,0].sum(1)
    require(mass.min()>0 and bank.min()>=0 and np.isfinite(bank).all(),'Invalid forecasts')
    np.testing.assert_allclose(bank.sum(2),np.tile(mass[:,None],(1,6)),rtol=0.,atol=1.e-10)
    np.testing.assert_allclose(y[train].sum(1),mass[:n],atol=1.e-10,rtol=0.)
    people,index,count = np.unique(d[train],return_inverse=True,return_counts=True)
    uniform = 1./(count[index]*len(people))
    w = uniform*mass[:n]
    w /= w.sum()
    # Refit 543 strictly within the outer fold, retaining its original training order.
    choice = base.choice(bank[:n],d[train],y[train])
    shares = bank/mass[:,None,None]
    start = np.einsum('ijk,j->ik',shares,choice)
    truth = y[train]/mass[:n,None]
    response = truth-start[:n]
    unit = max(1.e-6,np.sqrt(uniform@(response**2).mean(1)))
    delta = shares-shares.mean(1,keepdims=True)
    norm = max(1.e-6,np.sqrt(uniform@(delta[:n]**2).sum((1,2))))
    design = base.design(np.column_stack([delta.reshape(len(y),-1)/norm,np.full(len(y),.5)]),'diagonal')
    coef,_,_ = base.solve_fit(design[:n],response/unit,w,.25,False,False)
    anchor = base.project(start+unit*(design@coef))
    # Last donor is always the receiver. Its outcomes never enter the response slopes.
    assignment = np.r_[index,np.full(len(order)-n,len(people))]
    P = (np.arange(len(people)+1)[:,None]==assignment[None])*mass
    P /= P.sum(1,keepdims=True)
    blocks = []
    for z0 in (z[order],delta.reshape(len(y),-1),r[order]):
        donor = P@z0
        donor -= donor[:-1].mean(0)
        blocks.append(donor/max(1.e-6,np.sqrt((donor[:-1]**2).sum(1).mean())))
    default = weights(blocks,[0,1,2])
    alternatives = {'no_bank':weights(blocks,[0,2]),'no_reference':weights(blocks,[0,1]),
                    'constant':coefficients(np.ones((len(P),len(P))))}
    outputs,costs,changes = [],[],[]
    for mode in MODES:
        origin = start if mode=='no543' else anchor
        targets = slopes(truth-origin[:n],mode=='midpoint')
        observed = P[:-1,:n]@targets.reshape(n,-1)
        estimate = alternatives.get(mode,default)
        if mode=='no_deletions':
            estimate = estimate[:1]
        fitted = monotone((estimate@observed).reshape(len(estimate),6,-1))
        cost = envelope(fitted)
        query = origin[n:]
        if mode=='individual':
            move = np.stack([allocate(cost,row[None]) for row in query])
        else:
            move = np.broadcast_to(allocate(cost,query),query.shape)
        changes.append(move)
        outputs.append(mass[n:,None]*(query+move).clip(0.,1.))
        costs.append(cost)
    return np.stack(outputs),mass[n:,None]*anchor[n:],np.stack(costs),np.stack(changes)


def panel(root,site,latest,prev):
    d,y,rows,designs = sets.aligned(root,site,latest)
    full = designs[tuple(prev['measurements'])]
    widths = [v[1] for v in sets.model.LAYOUT[site].values()]
    z,r = prior.inputs(prior.prior.unpack(d,full,widths))
    roster = latest['roster']
    def archived(study,pin):
        folder = root.parent/('2026-12-18-citrate-'+study)
        receipt = sets.record(folder/'issued.json',pin)['sites'][site]
        require(receipt['roster']==roster==prev['roster'],'Roster mismatch')
        return np.load(sets.checked(folder/(site+'_pred.npz'),receipt['pred']))
    with archived('512','aebad2448d5744929c59cbd5189b557af6a0e560bad75e5b0b75a53a1cfe3d50') as f:
        np.testing.assert_array_equal(rows,f['rows'])
        nested,outer = f['training'],f['outer']
    with archived('543','fadc85f13c593a50a69d874c3f221f32403fbd817b408a06e51f1c3120d23c88') as f:
        np.testing.assert_array_equal(rows,f['rows'])
        anchor = f['pred'][f['names'].tolist().index('redistribute/diagonal')]
    prediction = np.full((len(MODES),len(d),6),np.nan)
    costs = np.full((len(nested),len(MODES),2,6,12),np.nan)
    changes = np.full_like(prediction,np.nan)
    baseline = np.full_like(anchor,np.nan)
    for i,person in enumerate(np.unique(d)):
        held = d==person
        masked = y.copy()
        masked[held] = np.nan
        prediction[:,held],baseline[held],costs[i],changes[:,held] = fit(
            held,d,nested[i],outer,masked,z,r)
    gap = abs(baseline-anchor).max()
    require(gap<1.e-11 and prediction.min()>=0 and abs(prediction.sum(2)-anchor.sum(1)).max()<1.e-12,
            'Invalid reconstructed spectra')
    file = root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=prediction,rows=rows,roster=roster,costs=costs,changes=changes)
    return dict(file=digest(file),roster=roster,donors=len(nested),rows=len(d),old_gap=gap)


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
        json.dump(dict(plan=PLAN,code=code,study=1009,previous=pools.PARENT,methods=NAMES,sites=sites),
                  out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
