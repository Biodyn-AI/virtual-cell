"""1006. Joint count regression with a shared effect per same-carbon partner."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from scripts import systems_compound_transport as parent
from scripts.systems_compound_transport import prior,inputs,b,store_npz

HOME = b.BASE/'2026-12-19-systems-compound-partners'
OLDER = parent.HOME
ISSUE = '74155fdf218a7ceb57625b0477084dc56ad1ad23208969f0b3f1252d94abc827'
PLAN = 'fc0e33467eeaf7197b7fc7858e5ac6d3384e6cb53ca285cdda8a5e4670e07def'
MODES = ('none','reverse','constant','unlinked','tumors','fixed','linear','joint')
NAMES = ['partners1006/'+k for k in MODES[:-1]]+['partners1006']


def check(kind,pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_compound_partners_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/(kind+'.sha256'),pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    old = prior.sets.record(OLDER/'issued.json',ISSUE)
    assert old['study']==1002 and old['names']==parent.NAMES
    parent.check('frozen',old['lock'])
    return old


def geometry(visible,width):
    features,partners = [],[]
    for z in visible:
        s = z[:,1:].sum(1,keepdims=True)
        features.extend([np.sqrt(z),.35*np.sqrt(z[:,1:]/(s+.02)),.18*np.log(s+.02)])
        if z.shape[1]==width+1:
            partners.append(3.*(z[:,1:]-s/width)/(s+.02))
    x = np.column_stack(features)
    design = np.stack(partners,axis=2) if partners else np.empty((len(x),width,0))
    return np.exp(-cdist(x,x,'sqeuclidean')/(.25*len(visible))),design


def conditional(kernel,design,train,query,response):
    """Eliminate the common sample kernel first, leaving a small partner regression."""
    t,w = len(train),response.shape[1]
    z = design[train].reshape(t,-1)
    fit = solve(kernel[np.ix_(train,train)],np.c_[response[train],z],assume_a='pos')
    weights = fit[:,:w]
    p = design.shape[2]
    base = np.zeros((len(query),w))
    if p:
        x = z.reshape(t*w,p)
        solved = fit[:,w:].reshape(t*w,p)
        beta = solve(np.eye(p)+x.T@solved,x.T@weights.ravel(),assume_a='pos')
        weights = weights-(solved@beta).reshape(t,w)
        base = design[query]@beta
    return base+kernel[np.ix_(query,train)]@weights


def predict(d,compounds,j):
    persons,inverse = np.unique(d,return_inverse=True)
    owner = np.r_[d,persons]
    observed = compounds[j][:,1:]
    width = observed.shape[1]
    mass = observed.sum(1)
    n = len(d)
    assert len(observed)==len(owner)
    valid = mass>0
    valid[:n] &= valid[n:][inverse]
    r,z = geometry([v for i,v in enumerate(compounds) if i!=j],width)
    bank = np.zeros((n,len(MODES),width))
    for k,mode in enumerate(MODES):
        design = z[:,:,:0] if mode=='none' else z[:,::-1] if mode=='reverse' else z
        kernel = np.full(r.shape,2.)
        if mode!='linear':
            kernel += .25*r**5+.75*np.sqrt(r)
        if mode!='unlinked':
            kernel += .2*np.equal.outer(owner,owner)*(1. if mode=='constant' else r)
        for person in persons:
            query = np.flatnonzero(d==person)
            use = valid.copy()
            use[query] = False
            if mode=='tumors':
                use[n:] = False
            train = np.flatnonzero(use)
            assert len(train) and not np.isin(query,train).any()
            K = kernel.copy()
            K[train,train] += .12 if mode=='fixed' else .055+.003/mass[train]
            response = np.full_like(observed,np.nan)
            response[train] = observed[train]/mass[train,None]-1./width
            fitted = 1./width+conditional(K,design,train,query,response)
            bank[query,k] = prior.latent.project(fitted)
    np.testing.assert_allclose(bank.sum(2),1.,atol=1.e-12,rtol=0.)
    assert bank.min()>=0.
    return bank,valid[:n]


def issue(pin):
    earlier = check('frozen',pin)
    sites = {}
    for site in prior.SITES:
        d,rows,compounds,labels = inputs(site)
        pred = np.zeros((len(d),len(labels),len(MODES),5))
        valid = np.zeros((len(d),len(labels)),bool)
        for j,z in enumerate(compounds):
            pred[:,j,:,:z.shape[1]-1],valid[:,j] = predict(d,compounds,j)
        file = site+'_pred.npz'
        with np.load(b.checked(OLDER/file,earlier['sites'][site]['file'])) as old:
            for k,v in [('rows',rows),('compounds',labels),('valid',valid)]:
                np.testing.assert_equal(old[k],v)
        stamp = store_npz(HOME/file,pred=pred,rows=rows,compounds=labels,valid=valid,names=NAMES)
        sites[site] = dict(file=stamp,n=len(d),people=len(np.unique(d)),eligible=int(valid.sum()))
        print(site,sites[site],flush=True)
    check('frozen',pin)
    note = dict(study=1006,prior=ISSUE,plan=PLAN,lock=pin,names=NAMES,sites=sites)
    with (HOME/'issued.json').open('x') as out:
        json.dump(note,out,indent=2)
    print('Issued',b.digest(HOME/'issued.json'))


if __name__=='__main__':
    issue(sys.argv[1])
