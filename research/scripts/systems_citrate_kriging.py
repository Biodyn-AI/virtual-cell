"""999. Paired Gaussian prediction with nested, donor-block error shrinkage."""
import itertools
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.distance import cdist

from scripts import systems_citrate_convolution as prior
from scripts.systems_citrate_generator import CORE
from scripts import systems_citrate_pools as pools
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

sets,latent = prior.sets,prior.latent
PLAN = '1d5eb542b7f14c677d3c53a847f4b2fbb66467133209c45eff961882d19a0b50'
PROTO = 'docs/systems_citrate_kriging_plan.md'
CODE = ('scripts/systems_citrate_kriging.py','scripts/systems_citrate_kriging_score.py',
        'tests/test_systems_citrate_kriging.py',*prior.CODE)
PRIOR_ISSUE = '03c454e683d9a76cd25a5acb8e6aa09f974fedbe1ee45de1359cb6352f893ab6'
MODES = ('unpaired_gp','independent_gp','shared_risk','equal_gp','one_role','root_only','squared_risk','full')
NAMES = ['kriging999/'+k for k in MODES[:-1]]+['kriging999']


def kernels(z,d,tumor,roles):
    distance = cdist(z,z,'sqeuclidean')
    same_role = np.equal.outer(tumor,tumor) if roles else 1.
    same_person = np.equal.outer(d,d)
    forms = itertools.product((.05,.5),(0.,.5),(.1,1.))
    return np.stack([2.+.5*same_role+(.3+.7*same_role)*np.exp(-distance/h)+a*same_person+b*np.eye(len(d))
                     for h,a,b in forms])


def unpack(d,full,widths):
    """Retain one matched reference row per person, independently of tumor count."""
    ncol = 31+sum(2*w-1 for w in widths)
    x = full[:,:ncol]
    ref = x-full[:,ncol:2*ncol]
    known = full[:,2*ncol:2*ncol+6]
    people,one,key = np.unique(d,return_index=True,return_inverse=True)
    np.testing.assert_allclose(ref,ref[one][key],atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(known,known[one][key],atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(known.sum(1),1.-ref[:,9],atol=1.e-10,rtol=0.)
    both = np.vstack([x,ref[one]])
    require(both.min()>=-1.e-12 and both.max()<=1.+1.e-12,'Invalid companion')
    raw = both.clip(0.,1.)
    sizes = [4,5,6,4,5,6,*widths]
    companions = []
    for j,c in enumerate(sizes):
        pos = sum(sizes[:j])+int(j>=2)
        companions.append(raw[:,pos:pos+c])
    return dict(raw=raw,companions=companions,known=known[one],people=people,key=key)


def target(d,x,y,j):
    """The target profile is a response only. Citrate mass is a permitted input."""
    n = len(d)
    d_all = np.concatenate([d,x['people']])
    tumor = np.arange(len(d_all))<n
    compounds = x['companions']
    def features(only_root):
        pieces = []
        for i,z in enumerate(compounds):
            if i==j:
                continue
            pieces.append(np.sqrt(z))
            if not only_root:
                size = .02+z[:,1:].sum(1,keepdims=True)
                pieces.extend([.5*np.sqrt(z[:,1:]/size),.25*np.log(size)])
        z = np.column_stack(pieces)/np.sqrt(len(compounds)-int(j is not None))
        if j is None:
            z = np.column_stack([z,.25*np.log(1.-x['raw'][:,9]+.02)])
        return z
    if j is None:
        observed = np.vstack([y,x['known']])
        joint = pools.carbon.joint(x['raw'][:,:10])
        weights = joint.reshape(len(joint),-1)[:,1:]@pools.SPECTRUM.T
        start = weights/weights.sum(1,keepdims=True)
    else:
        observed = compounds[j][:,1:]
        start = np.full_like(observed,1./observed.shape[1])
    valid = observed.sum(1)>0
    valid[:n] &= valid[n:][x['key']]
    z = features(False)
    maps = {'full':kernels(z,d_all,tumor,True),'one_role':kernels(z,d_all,tumor,False),
            'root_only':kernels(features(True),d_all,tumor,True)}
    return dict(d=d_all,observed=observed,valid=valid,start=start,maps=maps)


def condition(K,training,blocks,query,known,residual):
    """Invert only the development covariance. Delete whole tumor blocks for tuning."""
    Q = np.linalg.inv(K[:,training][:,:,training])
    responses = residual[training]
    solved = Q@responses
    cv = np.empty((sum(map(len,blocks)),len(K),residual.shape[1]))
    for block in blocks:
        deleted = np.linalg.solve(Q[:,block][:,:,block],solved[:,block])
        cv[block] = responses[block,None,:]-deleted.transpose(1,0,2)
    cross = K[:,query][:,:,training]
    held = cross@solved
    if len(known):
        # A single scalar Schur complement adds the receiver's measured reference.
        j = known.item()
        link = K[:,training,j,None]
        adjust = K[:,query,j,None]-cross@(Q@link)
        var = K[:,j,j,None,None]-link.transpose(0,2,1)@(Q@link)
        change = residual[j]-link.transpose(0,2,1)@solved
        held += adjust*(change/var)
    return cv,held.transpose(1,0,2)


def shrink(error,u,mode):
    """Minimize a channel-specific quadratic with sum-one signed coefficients."""
    width = error.shape[1]
    if mode=='equal_gp':
        return np.full((error.shape[2],width),1./width)
    e = error.transpose(2,0,1)
    scale = np.maximum(.002,np.sqrt(np.mean(e**2,axis=2)))
    if mode=='squared_risk':
        scale = np.ones_like(scale)
    gram = e.transpose(0,2,1)@(e*(u/scale)[:,:,None])
    pooled = gram.mean(0)
    if mode=='shared_risk':
        gram[:] = pooled
    ridge = .1*max(1.e-8,np.trace(pooled)/width)
    A = .6*gram+.4*pooled+ridge*np.eye(width)
    t = np.linalg.solve(A,np.ones((*A.shape[:-1],1)))[:,:,0]
    return t/t.sum(1,keepdims=True)


def project(bank):
    return latent.project(bank.reshape(-1,bank.shape[-1])).reshape(bank.shape)


def fold(t,held,observed):
    n = len(held)
    d = t['d']
    query = np.flatnonzero(held)
    owner = d[query[0]]
    require(held.dtype==bool and np.array_equal(d[:n]==owner,held) and
            np.isnan(observed[query]).all(),'Incomplete target exclusion')
    use = np.flatnonzero((~held)&t['valid'][:n])
    start = t['start']
    coefs = np.zeros((len(MODES),start.shape[1],8))
    if not len(use):
        return np.tile(start[query],(len(MODES),1,1)),coefs,True
    refs = np.flatnonzero(t['valid'][n:])+n
    active = np.r_[use,refs]
    mass = observed[active].sum(1)
    require(mass.min()>0 and np.isfinite(mass).all(),'Missing active response')
    residual = np.full_like(observed,np.nan)
    residual[active] = observed[active]/mass[:,None]-start[active]
    blocks = [np.flatnonzero(d[use]==k) for k in np.unique(d[use])]
    w = latent.donor_weights(d[use])*mass[:len(use)]
    w /= w.sum()
    banks = {}
    for k in ('full','unpaired_gp','one_role','root_only'):
        R = refs[:0] if k=='unpaired_gp' else refs
        training = np.r_[use,R[d[R]!=owner]]
        known = R[d[R]==owner]
        cv,est = condition(t['maps'].get(k,t['maps']['full']),training,blocks,query,known,residual)
        err = project(cv+start[use,None])-observed[use,None]/mass[:len(use),None,None]
        banks[k] = err,project(est+start[query,None])
    predictions = []
    for a,k in enumerate(MODES):
        err,est = banks.get(k,banks['full'])
        indices = [0,1,4,5] if k=='independent_gp' else list(range(8))
        coef = shrink(err[:,indices],w,k)
        coefs[a][:,indices] = coef
        predictions.append(latent.project(np.einsum('nic,ci->nc',est[:,indices],coef)))
    np.testing.assert_allclose(coefs.sum(2),1.,atol=1.e-11,rtol=0.)
    return np.stack(predictions),coefs,False


def panel(root,site,latest,prev):
    d,y,rows,designs = sets.aligned(root,site,latest)
    full = designs[tuple(prev['measurements'])]
    widths = [v[1] for v in sets.model.LAYOUT[site].values()]
    x = unpack(d,full,widths)
    roster = latest['roster']
    require(prev['roster']==roster,'Wrong panel')
    compounds = CORE+list(sets.model.LAYOUT[site])
    prediction = np.full((len(MODES),len(d),6),np.nan)
    aux = np.zeros((len(d),len(compounds),len(MODES),5))
    valid = np.zeros(aux.shape[:2],bool)
    mass = 1.-x['raw'][:len(d),9]
    require(mass.min()>0,'Missing citrate mass')
    coefs = np.zeros((len(x['people']),len(compounds)+1,len(MODES),6,8))
    empty = 0
    for target_ix,j in enumerate([None,*range(len(compounds))]):
        t = target(d,x,y,j)
        c = t['start'].shape[1]
        if j is not None:
            valid[:,j] = t['valid'][:len(d)]
        for i,person in enumerate(x['people']):
            held = d==person
            masked = t['observed'].copy()
            masked[np.flatnonzero(held)] = np.nan
            est,weights,absent = fold(t,held,masked)
            coefs[i,target_ix,:,:c] = weights
            empty += int(absent)
            if j is None:
                prediction[:,held] = est*mass[held,None]
            else:
                aux[held,j,:,:c] = est.transpose(1,0,2)
    measured = np.zeros((*valid.shape,6))
    for j,z in enumerate(x['companions']):
        measured[:,j,:z.shape[1]] = z[:len(d)]
    require(prediction.min()>=0 and abs(prediction.sum(2)-mass).max()<1.e-12,'Invalid citrate spectrum')
    loss = latent.masked_loss(dict(x=measured,valid=valid),aux)
    old = root.parent/'2026-12-19-systems-citrate-convolution'
    receipt = sets.record(old/'issued.json',PRIOR_ISSUE)['sites'][site]
    with np.load(sets.checked(old/(site+'_pred.npz'),receipt['file'])) as f:
        np.testing.assert_equal(rows,f['rows'])
        np.testing.assert_equal(valid,f['valid'])
        require(f['compounds'].tolist()==compounds,'Wrong compound order')
    file = root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=prediction,aux=loss,conditional=aux,valid=valid,
                 compounds=compounds,rows=rows,roster=roster,coefficients=coefs)
    return dict(file=digest(file),roster=roster,donors=len(x['people']),rows=len(d),
                absent=empty,max_weight=float(abs(coefs).max()))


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
        print(site,sites[site]['max_weight'],flush=True)
    path = root/'issued.json'
    with path.open('x') as out:
        json.dump(dict(plan=PLAN,code=code,study=999,previous=pools.PARENT,methods=NAMES,sites=sites),
                  out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
