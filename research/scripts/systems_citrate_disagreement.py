"""1004. Condition citrate corrections on directions of measurement disagreement."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from scripts import systems_citrate_kriging as prior
from scripts.systems_citrate_joint_parent import digest, require, REPO, SITES

sets,pools = prior.sets,prior.pools
base = pools.base
PLAN = 'aad96aed5f9c043560269d4e3d8b359fc9266fdb3f1a9a9c32ad99ecdf047f92'
PROTO = 'docs/systems_citrate_disagreement_plan.md'
CODE = ('scripts/systems_citrate_disagreement.py','scripts/systems_citrate_disagreement_score.py',
        'tests/test_systems_citrate_disagreement.py',*prior.CODE)
MODES = ('no_reference','constant','equal_noise','unattenuated','isotropic','rotated','no543','full')
NAMES = ['disagreement1004/'+key for key in MODES[:-1]]+['disagreement1004']


def inputs(x):
    """Use only the measured total, non-citrate profiles and matched non-tumor sample."""
    key = x['key']
    n = len(key)
    columns = []
    for z in x['companions']:
        t = np.sqrt(z[:n])
        columns.extend([t,t-np.sqrt(z[n:][key])])
    context = np.column_stack(columns)/np.sqrt(len(x['companions']))
    context = np.column_stack([context,.25*np.log(1.-x['raw'][:n,9]+.02)])
    observed = x['known']
    residual = np.zeros_like(observed)
    keep = observed.sum(1)>0
    if keep.any():
        joint = pools.carbon.joint(x['raw'][n:,:10][keep])
        theory = joint.reshape(len(joint),-1)[:,1:]@pools.SPECTRUM.T
        reference = observed[keep]
        residual[keep] = reference/reference.sum(1,keepdims=True)-theory/theory.sum(1,keepdims=True)
    require(np.isfinite(residual).all(),'Invalid non-tumor reference')
    return context,residual[key]


def similarity(z,weights):
    n = len(weights)
    dist = cdist(z,z,'sqeuclidean')
    width = max(1.e-6,weights@dist[:n,:n]@weights)
    return .25+.75*np.exp(-dist/width)


def posterior(U,similar,precision,equal_noise):
    """Return conditional weights and the fraction of resolved variance for each query."""
    n = len(precision)
    N = len(U)
    flat = U.reshape(6*N,-1)
    # Construct only training columns. A held specimen is never an observation.
    cov = (flat@flat[:6*n].T).reshape(N,6,n,6)
    cov *= similar[:,None,:n,None]
    ix = np.arange(n)
    noise = np.eye(6)/6
    if not equal_noise:
        noise = (noise+cov[ix,:,ix,:])/2.
    cov[ix,:,ix,:] += noise/precision[:,None,None]
    cross = cov[n:].reshape(-1,6*n)
    gain = solve(cov[:n].reshape(6*n,-1),cross.T,assume_a='pos').T
    resolved = (gain*cross).reshape(N-n,-1).sum(1)
    total = np.sum(U[n:]**2,axis=(1,2))
    support = np.divide(resolved,total,out=np.zeros_like(total),where=total>0.)
    require(support.min()>=-1.e-11 and support.max()<=1.+1.e-11,'Invalid variance reduction')
    return gain.reshape(-1,6,6*n),support.clip(0.,1.)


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
    ref_norm = max(1.e-6,np.sqrt(uniform@np.sum(r[train]**2,axis=1)))
    U = np.concatenate([np.sqrt(.75)*delta.transpose(0,2,1)/norm,.5*r[order,:,None]/ref_norm],axis=2)
    S = similarity(z[order],uniform)
    # The nominee and the two mean/attenuation controls use identical covariance.
    precision = w*len(people)
    standard = posterior(U,S,precision,False)
    outputs,coverage,changes = [],[],[]
    for mode in MODES:
        directions = U
        if mode=='no_reference':
            directions = U[:,:,:-1]
        elif mode=='rotated':
            directions = U.copy()
            directions[:n] = np.roll(directions[:n],1,axis=0)
        elif mode=='isotropic':
            directions = np.broadcast_to((np.eye(6)-1./6)/np.sqrt(5.),(len(d),6,6))
        if mode in ('no543','unattenuated','full'):
            gain,support = standard
        else:
            similarity_matrix = np.ones_like(S) if mode=='constant' else S
            gain,support = posterior(directions,similarity_matrix,precision,mode=='equal_noise')
        origin = start if mode=='no543' else anchor
        change = gain@(truth-origin[:n]).ravel()
        update = change if mode=='unattenuated' else support[:,None]*change
        outputs.append(mass[n:,None]*base.project(origin[n:]+update))
        coverage.append(support)
        changes.append(change)
    return np.stack(outputs),mass[n:,None]*anchor[n:],np.stack(coverage),np.stack(changes)


def panel(root,site,latest,prev):
    d,y,rows,designs = sets.aligned(root,site,latest)
    full = designs[tuple(prev['measurements'])]
    widths = [v[1] for v in sets.model.LAYOUT[site].values()]
    z,r = inputs(prior.unpack(d,full,widths))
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
    support = np.full(prediction.shape[:2],np.nan)
    changes = np.full_like(prediction,np.nan)
    baseline = np.full_like(anchor,np.nan)
    for i,person in enumerate(np.unique(d)):
        held = d==person
        masked = y.copy()
        masked[held] = np.nan
        prediction[:,held],baseline[held],support[:,held],changes[:,held] = fit(
            held,d,nested[i],outer,masked,z,r)
    gap = abs(baseline-anchor).max()
    require(gap<1.e-11 and prediction.min()>=0 and abs(prediction.sum(2)-anchor.sum(1)).max()<1.e-12,
            'Invalid reconstructed spectra')
    file = root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=prediction,rows=rows,roster=roster,support=support,changes=changes)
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
        json.dump(dict(plan=PLAN,code=code,study=1004,previous=pools.PARENT,methods=NAMES,sites=sites),
                  out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
