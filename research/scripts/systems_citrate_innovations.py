"""1011. Nested prediction errors in companion profiles as evidence for missed changes."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.distance import cdist

from scripts import systems_citrate_thresholds as prior
from scripts.systems_citrate_kriging import unpack
from scripts.systems_citrate_joint_parent import digest, require, REPO, SITES

sets,pools,base = prior.sets,prior.pools,prior.base
PLAN = '5f8df729666e6d5da46cee8abbb461e446e2cab3b61e3aca5f173606623a9fdf'
PROTO = 'docs/systems_citrate_innovations_plan.md'
CODE = ('scripts/systems_citrate_innovations.py','scripts/systems_citrate_innovations_score.py',
        'tests/test_systems_citrate_innovations.py',*prior.CODE)
EARLIER = '0ba4dea05223782e208a84eb038e3068474d52ab716aa47b3ea7bf80b2fe3be5'
MODES = ('unrestricted','replace','paired','displaced','constant','squared','common','full')
NAMES = ['innovations1011/'+k for k in MODES[:-1]]+['innovations1011']


def companions(profiles,d):
    """Prepare observations and a fixed kernel for predicting each tissue difference."""
    n = len(d)
    users,index = np.unique(d,return_inverse=True)
    blocks,distances = [],[]
    for z in profiles:
        require(len(z)==n+len(users) and np.isfinite(z).all() and z.min()>=0,'Invalid profile')
        size = z[:,1:].sum(1)
        shape = np.divide(z[:,1:],size[:,None],where=size[:,None]>0,out=np.zeros_like(z[:,1:]))
        t,r = size[:n],size[n:][index]
        weight = (t/(t+.02))*(r/(r+.02))
        valid = weight>0
        count = np.bincount(index[valid],minlength=len(users))[index]
        noise = np.zeros(n)
        noise[valid] = count[valid]*(.08+.002/t[valid]+.002/r[valid])
        response = shape[:n]-shape[n:][index]
        blocks.append((response,weight,noise))
        vec = np.column_stack((np.sqrt(z),.35*np.sqrt(z[:,1:]/(size[:,None]+.02)),.18*np.log(size+.02)))
        paired = np.column_stack((vec[:n],vec[:n]-vec[n:][index]))
        distances.append(cdist(paired,paired,'sqeuclidean'))
    output = []
    for j,(y,w,noise) in enumerate(blocks):
        # Exclude j before taking distances. Its values enter only its observed discrepancy.
        D = np.mean(distances[:j]+distances[j+1:],axis=0)
        output.append((y,w,.5+.5*np.exp(-D/.05),noise))
    return output


def discrepancy(d,held,Y,W,K,noise):
    """Omit the receiver from all fits and each training person's block in turn."""
    idx = np.flatnonzero((W>0)&~held)
    if not len(idx):
        return W[:,None]*Y
    inverse = np.linalg.inv(K[np.ix_(idx,idx)]+np.diag(noise[idx]))
    solved = inverse@Y[idx]
    errors = np.zeros_like(Y)
    errors[held] = Y[held]-K[held][:,idx]@solved
    # Block inverse identity gives all deleted residuals without hundreds of refits.
    for person in np.unique(d[idx]):
        ix = np.flatnonzero(d[idx]==person)
        errors[idx[ix]] = np.linalg.solve(inverse[np.ix_(ix,ix)],solved[ix])
    return W[:,None]*errors


def restrict(starts,wish,free):
    """Project onto the common feasible change, holding every other channel fixed."""
    x = np.zeros_like(wish)
    lower = starts[:,free].min(0)
    if free.sum()<2 or lower.sum()==0.:
        return x
    z = lower+wish[free]
    threshold = np.max((np.sort(z)[::-1].cumsum()-lower.sum())/np.arange(1,len(z)+1))
    x[free] = np.maximum(0.,z-threshold)-lower
    require(abs(x.sum())<1.e-12 and (starts+x).min()>=-1.e-12,'Invalid share transfer')
    return x


def propose(Z,Y,weights,squared):
    """Use a single robust weight per person for the six signed changes."""
    X = Z[:-1]
    scale = max(1.e-12,np.mean(Y**2))
    b = np.zeros((X.shape[1],6))
    for _ in range(1 if squared else 8):
        w = weights if squared else weights/np.sqrt(1.+((Y-X@b)**2).mean(1)/scale)
        b = np.linalg.solve(X.T@(w[:,None]*X)+.25*np.eye(X.shape[1]),X.T@(w[:,None]*Y))
    return Z[-1]@b


def anchor(d,held,nested,outer,y):
    """Recover 543 using only this receiver's double-exclusion packet."""
    train = ~held
    require(held.dtype==bool and np.unique(d[held]).size==1 and
            not np.intersect1d(d[held],d[train]).size and np.isnan(nested[held]).all() and
            np.isnan(y[held]).all() and np.isfinite(y[train]).all(),'Invalid held fold')
    bank = np.where(held[:,None,None],outer,nested)
    mass = bank[:,0].sum(1)
    require(mass.min()>0 and bank.min()>=0 and np.isfinite(bank).all(),'Invalid forecasts')
    np.testing.assert_allclose(bank.sum(2),np.tile(mass[:,None],(1,6)),rtol=0.,atol=1.e-10)
    np.testing.assert_allclose(y[train].sum(1),mass[train],atol=1.e-10,rtol=0.)
    people,index,count = np.unique(d[train],return_inverse=True,return_counts=True)
    uniform = 1./(count[index]*len(people))
    w = uniform*mass[train]
    choice = base.choice(bank[train],d[train],y[train])
    shares = bank/mass[:,None,None]
    start = np.einsum('ijk,j->ik',shares,choice)
    response = y[train]/mass[train,None]-start[train]
    unit = max(1.e-6,np.sqrt(uniform@(response**2).mean(1)))
    delta = shares-shares.mean(1,keepdims=True)
    norm = max(1.e-6,np.sqrt(uniform@(delta[train]**2).sum((1,2))))
    design = base.design(np.column_stack([delta.reshape(len(y),-1)/norm,np.full(len(y),.5)]),'diagonal')
    coef,_,_ = base.solve_fit(design[train],response/unit,w/w.sum(),.25,False,False)
    return base.project(start+unit*(design@coef)),mass,people


def fit(d,held,nested,outer,y,inputs,previous,moves):
    A,mass,people = anchor(d,held,nested,outer,y)
    q = mass[held,None]
    initial = previous/q
    require(initial.shape==moves.shape==A[held].shape and initial.min()>=0 and
            abs(initial-A[held]-moves).max()<1.e-10 and abs(moves-moves[0]).max()<1.e-12,
            'Invalid prior change')
    free = abs(moves[0])<1.e-12
    membership = np.vstack([np.equal.outer(people,d),held])
    P = membership*mass
    weights = P[:-1].sum(1)/membership[:-1].sum(1)
    weights /= weights.sum()
    P /= P.sum(1,keepdims=True)
    targets = P[:-1,~held]@(y[~held]/mass[~held,None]-A[~held])
    def standardized(signal):
        v = P@signal
        return v/max(.005,np.sqrt((v[:-1]**2).sum(1).mean()))
    parts = [standardized(discrepancy(d,held,*block)) for block in inputs]
    paired = [standardized(W[:,None]*Y) for Y,W,_,_ in inputs]
    def join(columns):
        return np.column_stack(columns)/np.sqrt(len(columns))
    X = join(parts)
    shifted = np.vstack([np.roll(X[:-1],1,axis=0),X[-1]])
    controls = dict(displaced=shifted,paired=join(paired),constant=np.ones((len(P),1)),common=join(parts[:6]))
    out,changes,proposals = [],[],[]
    for mode in MODES:
        wish = propose(controls.get(mode,X),targets,weights,mode=='squared')
        allowed = np.ones(6,bool) if mode in ('unrestricted','replace') else free
        start = A[held] if mode=='replace' else initial
        change = restrict(start,wish,allowed)
        proposals.append(wish)
        out.append(q*np.maximum(start+change,0.))
        changes.append(np.broadcast_to(change,start.shape))
    return np.stack(out),np.stack(changes),np.stack(proposals),X,free,q*A[held]


def panel(root,site,latest,prev,older):
    d,y,rows,designs = sets.aligned(root,site,latest)
    full = designs[tuple(prev['measurements'])]
    widths = [v[1] for v in sets.model.LAYOUT[site].values()]
    inputs = companions(unpack(d,full,widths)['companions'],d)
    roster = latest['roster']
    def archived(study,pin):
        folder = root.parent/('2026-12-18-citrate-'+study)
        receipt = sets.record(folder/'issued.json',pin)['sites'][site]
        require(receipt['roster']==roster==prev['roster']==older['roster'],'Roster mismatch')
        return np.load(sets.checked(folder/(site+'_pred.npz'),receipt['pred']))
    with archived('512','aebad2448d5744929c59cbd5189b557af6a0e560bad75e5b0b75a53a1cfe3d50') as f:
        np.testing.assert_array_equal(rows,f['rows'])
        nested,outer = f['training'],f['outer']
    with archived('543','fadc85f13c593a50a69d874c3f221f32403fbd817b408a06e51f1c3120d23c88') as f:
        np.testing.assert_array_equal(rows,f['rows'])
        old = f['pred'][f['names'].tolist().index('redistribute/diagonal')]
    previous = root.parent/'2026-12-19-systems-citrate-thresholds'/(site+'_pred.npz')
    with np.load(sets.checked(previous,older['file'])) as f:
        np.testing.assert_array_equal(rows,f['rows'])
        require(f['names'].tolist()==prior.NAMES,'Wrong prior methods')
        first,moves = f['pred'][-1],f['changes'][-1]
    pred = np.full((len(MODES),len(d),6),np.nan)
    changes = np.full_like(pred,np.nan)
    baseline = np.full_like(old,np.nan)
    proposals,features,allowed = [],[],[]
    for i,person in enumerate(np.unique(d)):
        held = d==person
        masked = y.copy()
        masked[held] = np.nan
        out,edit,proposal,X,free,check = fit(d,held,nested[i],outer,masked,inputs,first[held],moves[held])
        pred[:,held],changes[:,held],baseline[held] = out,edit,check
        proposals.append(proposal)
        features.append(X)
        allowed.append(free)
    gap = abs(baseline-old).max()
    require(gap<1.e-11 and pred.min()>=0 and abs(pred.sum(2)-old.sum(1)).max()<1.e-12,
            'Invalid reconstructed spectra')
    file = root/(site+'_pred.npz')
    with file.open('xb') as f:
        np.savez(f,names=NAMES,pred=pred,rows=rows,roster=roster,changes=changes,
                 proposals=proposals,features=features,allowed=allowed)
    return dict(file=digest(file),roster=roster,donors=len(nested),rows=len(d),old_gap=gap,
                free=np.asarray(allowed).sum(1).tolist())


def issue(root):
    code = {k:digest(REPO/k) for k in CODE}
    require(__debug__ and digest(REPO/PROTO)==PLAN and
            {line[66:]:line[:64] for line in (root/'program.sha256').read_text().splitlines()}==
            {**code,PROTO:PLAN},'Invalid program')
    earlier = sets.record(root.parent/sets.FOLDER/'issued.json',sets.PREV)
    prev = sets.record(root.parent/'2026-12-19-systems-citrate-subsets'/'issued.json',pools.PARENT)
    old = sets.record(root.parent/'2026-12-19-systems-citrate-thresholds'/'issued.json',EARLIER)
    require(old['study']==1009 and old['methods']==prior.NAMES,'Changed 1009')
    sites = {}
    for site in SITES:
        sites[site] = panel(root,site,earlier['sites'][site],prev['sites'][site],old['sites'][site])
        print(site,sites[site]['old_gap'],flush=True)
    path = root/'issued.json'
    with path.open('x') as out:
        json.dump(dict(plan=PLAN,code=code,study=1011,previous=pools.PARENT,earlier=EARLIER,
                       methods=NAMES,sites=sites),out,indent=2,allow_nan=False)
    print(digest(path))


if __name__=='__main__':
    issue(Path(sys.argv[1]).resolve())
