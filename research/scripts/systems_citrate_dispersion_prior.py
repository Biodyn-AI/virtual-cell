"""Post hoc decomposition of variance evidence with issued 1027 spreads."""
from pathlib import Path
import json
import sys
import numpy as np
from scripts import systems_citrate_dispersion as model
from scripts.systems_citrate_joint_parent import digest,require,REPO,SITES

ISSUE='bafee829969fe154319b0886edd39b552fb183010eb40c784c3e820a713fa390'
PLAN='35961f49952c7e1c335b2e55e52e21e10517e39fbc553b83cd42859f6fe89170'


def recover(C,h,s,spreads):
    """Condition directly and check the corresponding precision-diagonal identity."""
    train=np.flatnonzero(~h)
    cross=C[h][:,~h]
    V=C.diagonal()[h]-np.einsum('ij,ji->i',cross,np.linalg.solve(C[~h][:,~h],cross.T))
    checks=[]
    for j in np.flatnonzero(h):
        ix=np.r_[train,j]
        checks.append(1./np.linalg.inv(C[np.ix_(ix,ix)])[-1,-1])
    D=(spreads/s)**2*(len(train)+4)/V[:,None,None]
    gap=max(np.ptp(D,axis=0).max(),abs(V-checks).max())
    require(gap<1.e-10 and D.min()>=.25-1.e-12,'Inconsistent variance evidence')
    return .25/D.mean(0),gap


def panel(root,site,visible,measurements,issue):
    # The historic loader also returns tumor outcomes. Discard them immediately.
    d,_,rows,designs=model.sets.aligned(root,site,visible)
    dims=[v[1] for v in model.sets.model.LAYOUT[site].values()]
    x=model.prior.unpack(d,designs[tuple(measurements)],dims)
    inputs=model.prior.visible(x,1.-x['raw'][:len(d),9])
    bank_folder=root.parent/'2026-12-18-citrate-512'
    ledger=model.sets.record(bank_folder/'issued.json',
           'aebad2448d5744929c59cbd5189b557af6a0e560bad75e5b0b75a53a1cfe3d50')['sites'][site]
    with np.load(model.sets.checked(bank_folder/(site+'_pred.npz'),ledger['pred'])) as f:
        np.testing.assert_array_equal(rows,f['rows'])
        outer,nested=f['outer'],f['training']
    with np.load(model.sets.checked(root/(site+'_pred.npz'),issue['file'])) as f:
        np.testing.assert_array_equal(rows,f['rows'])
        weights,spreads=f['weights'],f['spreads']
    same=np.equal.outer(d,d)
    terms=[]
    gap=0.
    for i,person in enumerate(np.unique(d)):
        h=d==person
        raw=np.where(h[:,None,None],outer,nested[i])
        mass=raw[:,0].sum(1)
        shares=raw/mass[:,None,None]
        within=inputs-(same@(mass[:,None]*inputs))/(same@mass)[:,None]
        u=(mass/same.sum(1))[~h]
        u/=u.sum()
        def gram(z):
            zz=z-np.average(z[~h],axis=0,weights=u)
            unit=max(1.e-4,np.linalg.norm(zz[~h]*np.sqrt(u[:,None])))
            centered=zz/np.maximum(np.linalg.norm(zz,axis=1,keepdims=True)/3.,unit)
            return centered@centered.T
        dev=(shares-shares.mean(1,keepdims=True)).reshape(len(d),-1)
        C=.20*(1.+(gram(inputs)+gram(within)+gram(dev))/3.)+.35*same+.65*np.eye(len(d))
        fraction,delta=recover(C,h,model.laws(shares,mass,~h)[h],spreads[h])
        gap=max(gap,delta)
        terms.append(fraction)
    fraction=np.stack(terms)
    per_channel=(fraction*weights).sum(1).mean(0)
    return dict(mean=fraction.mean((0,2)).tolist(),weighted=per_channel.mean(),
                by_channel=per_channel.tolist(),folds=fraction.tolist(),max_gap=gap)


def run(root):
    require(__debug__ and digest(REPO/'docs/systems_citrate_dispersion_prior_plan.md')==PLAN,
            'Invalid plan')
    signed=model.sets.record(root/'issued.json',ISSUE)
    earlier=model.sets.record(root.parent/model.sets.FOLDER/'issued.json',model.sets.PREV)
    prev=model.sets.record(root.parent/'2026-12-19-systems-citrate-subsets'/'issued.json',model.pools.PARENT)
    sites={k:panel(root,k,earlier['sites'][k],prev['sites'][k]['measurements'],
                   signed['sites'][k]) for k in SITES}
    file=root/'prior.json'
    with file.open('x') as out:
        json.dump(dict(post_hoc=True,issue=ISSUE,plan=PLAN,code=digest(Path(__file__)),sites=sites),
                  out,indent=2,allow_nan=False)
    print(digest(file))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
