"""Reconstruct the diffusion features and solve for all graph corrections independently."""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.distance import pdist,squareform
from scripts import protein1070_score as score
from scripts.protein1070_score import prior,fit
from scripts.protein1059_verify import regress,raw

ISSUE = '96d1337f2d93bdfe85dbc8ebd0ec4587ea9e8d650f4f66de24e1f078f0d046b5'


def graph(x):
    d = np.round(squareform(pdist(x,'sqeuclidean')),12)
    limit = np.sort(d,1)[:,min(len(d)-1,24)]
    keep = d<=np.maximum.outer(limit,limit)
    np.fill_diagonal(keep,False)
    i,j = np.where(keep)
    scale = np.maximum(1.e-4,limit)
    edges = np.exp(-d[i,j]/np.sqrt(scale[i]*scale[j]))
    kernel = csr_matrix((edges,(i,j)),shape=d.shape)
    return kernel.multiply(1./np.asarray(kernel.sum(1))).tocsr()


def columns(a,b,p,q):
    # Rebuild midranks using cumulative tie counts, with no sort-order dependence.
    visible = np.empty_like(q,dtype=float)
    for i,values in enumerate(q.T):
        _,ix,count = np.unique(values,return_inverse=True,return_counts=True)
        visible[:,i] = (2*np.cumsum(count)-count)[ix]/(4*len(q))
    after = (p[0]+p[1]+p[2])/3.
    base = [after-a,after-b,after-(p[3]+p[5]+p[6])/3.]
    def smooth(k):
        cols = list(base)
        v = np.column_stack([*base,a,a**2])
        for i in range(12):
            v = (v+k@v)/2.
            if i in (0,3,11):
                u,r,z,m,s = np.split(v,5,axis=1)
                cols.extend([u,r,z,m-a,s-m*m])
        x = np.stack(cols,2)
        return x-x.mean(0)
    joint = graph(np.c_[visible,a])
    full = smooth(joint)
    order = np.arange(len(a))-1
    reverse = smooth(joint[order,:][:,order])
    return [full,smooth(graph(visible)),full*(np.arange(18)<3),smooth(graph(a)),full,full,
            full,full,full*(np.arange(18)<8),reverse]


def replay(root,pin):
    fit.old.net.frozen(root,'issue',ISSUE)
    proof = prior.read(prior.checked(root/'issued.json',pin))
    assert proof['lock']==ISSUE and proof['names']==fit.NAMES
    reader = fit.bank.base.reader()
    sites = fit.bank.source.site_map()
    queries = {}
    for site,people in sites.items():
        queries[site] = {}
        ids = []
        for key,digest in people.items():
            path = prior.BANK/'inputs'/(key+'.npz')
            with np.load(prior.checked(path,digest)) as f:
                ids.append(f['ids'])
                queries[site][key] = f['query']
        with np.load(prior.checked(root/(site+'.npz'),proof['files'][site+'.npz'])) as f:
            np.testing.assert_array_equal(np.concatenate(ids),f['ids'])
    gaps = {}
    for i in range(3):
        pair,allowed,_,blocks = fit.base.profiles(sites,i)
        assert proof['folds'][i]==dict(pair=pair,allowed=allowed)
        name = f'fit{i}.npz'
        with np.load(prior.checked(root/name,proof['files'][name])) as f:
            stats,weights = f['stats'],f['weights']
        moments = np.zeros_like(stats)
        for s,site in enumerate(allowed):
            for key,a,b,p in blocks(site):
                y = fit.bank.base.targets(reader,allowed,site,key)-a
                for j,x in enumerate(columns(a,b,p,queries[site][key])):
                    for m in range(6):
                        z = np.c_[y[:,m],x[:,m]]
                        moments[j,s,m] += z.T@z/(len(sites[site])*y.size)
        raw.near(moments,stats)
        w = np.stack([regress(v,k) for k,v in enumerate(moments)])
        raw.near(w,weights)
        for site in pair:
            forecasts = []
            for key,a,b,p in blocks(site):
                x = columns(a,b,p,queries[site][key])
                predictions = [fit.old.net.twin.project(a+(u*coef).sum(2))
                               for u,coef in zip(x,w,strict=True)]
                forecasts.append(np.stack(predictions))
            _,saved = score.forecasts(root,site,sites,proof)
            gap = float(np.max(abs(np.concatenate(forecasts,1)-saved)))
            assert gap<2.e-11
            gaps[site] = gap
            print(site,gap,flush=True)
    print(prior.write(root/'replay.json',dict(issue=pin,gaps=gaps)))


if __name__=='__main__':
    replay(Path(sys.argv[1]),sys.argv[2])
