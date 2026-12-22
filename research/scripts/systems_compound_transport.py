"""1002. Rank similarities by the distance between observed count distributions."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from scripts import systems_citrate_kriging as prior
from scripts import systems_division_renewal as b
from scripts.systems_division_memory import store_npz

HOME = b.BASE/'2026-12-19-systems-compound-transport'
OLDER = HOME.parent/'2026-12-19-systems-citrate-kriging'
ISSUE = 'd27f48f97a0682eb25616a888fa208b31b6ec0d8730aa11ac1fd0117c4d77597'
PLAN = 'efaa092f45d2652a6d0bf61cfd22979634380d8b84bca3a6f5554af710961173'
MODES = ('reverse','amount','shape','fixed','tumors','unlinked','joint')
NAMES = ['transport1002/'+k for k in MODES[:-1]]+['transport1002']


def check(kind,pin):
    b.require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_compound_transport_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/(kind+'.sha256'),pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    old = prior.sets.record(OLDER/'issued.json',ISSUE)
    assert old['study']==999 and old['methods']==prior.NAMES
    for path,value in old['code'].items():
        b.checked(Path(path),value)
    return old


def distance(z):
    tail = np.cumsum(z[:,:0:-1],axis=1)[:,::-1]
    soft = tail[:,1:]/(.02+tail[:,:1])
    def mean_distance(x):
        return cdist(x,x,'cityblock')/x.shape[1]
    return mean_distance(tail),mean_distance(soft)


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
    visible = [v for i,v in enumerate(compounds) if i!=j]
    amount,shape = np.mean([distance(v) for v in visible],axis=0)
    a,c = np.mean([distance(np.c_[v[:,0],v[:,:0:-1]]) for v in visible],axis=0)
    distances = dict(reverse=a+.25*c,amount=amount,shape=.25*shape)
    bank = np.zeros((n,len(MODES),width))
    for k,mode in enumerate(MODES):
        dist = distances.get(mode,amount+.25*shape)
        kernel = 1.+.3*np.exp(-dist/.04)+.7*np.exp(-dist/.20)
        if mode!='unlinked':
            kernel += .05*np.equal.outer(owner,owner)
        for person in persons:
            query = np.flatnonzero(d==person)
            # All tumors of this person are excluded, even when some have no target signal.
            use = valid.copy()
            use[query] = False
            if mode=='tumors':
                use[n:] = False
            train = np.flatnonzero(use)
            assert len(train) and not np.isin(query,train).any()
            noise = np.full(len(train),.08) if mode=='fixed' else .04+.002/mass[train]
            matrix = kernel[np.ix_(train,train)]+np.diag(noise)
            response = observed[train]/mass[train,None]-1./width
            beta = solve(matrix,response,assume_a='pos')
            fitted = 1./width+kernel[np.ix_(query,train)]@beta
            bank[query,k] = prior.latent.project(fitted)
    np.testing.assert_allclose(bank.sum(2),1.,atol=1.e-12,rtol=0.)
    assert bank.min()>=0.
    return bank,valid[:n]


def inputs(site):
    sets = prior.sets
    latest = sets.record(HOME.parent/sets.FOLDER/'issued.json',sets.PREV)['sites'][site]
    previous = sets.record(HOME.parent/'2026-12-19-systems-citrate-subsets'/'issued.json',prior.pools.PARENT)
    d,_,rows,designs = sets.aligned(HOME,site,latest)
    full = designs[tuple(previous['sites'][site]['measurements'])]
    widths = [v[1] for v in sets.model.LAYOUT[site].values()]
    compounds = prior.unpack(d,full,widths)['companions']
    return d,rows,compounds,prior.CORE+list(sets.model.LAYOUT[site])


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
    note = dict(study=1002,prior=ISSUE,plan=PLAN,lock=pin,names=NAMES,sites=sites)
    with (HOME/'issued.json').open('x') as out:
        json.dump(note,out,indent=2)
    print('Issued',b.digest(HOME/'issued.json'))


if __name__=='__main__':
    issue(sys.argv[1])
