"""Learn which protein corrections vary smoothly over cells from the same person."""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import csr_matrix,eye
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from scripts import protein1059_issue as base
from scripts.protein1059_issue import bank,old,read,write,check,checked

ROOT = base.ROOT.parent/'2026-12-21-protein-1059'
PARENT = '22418e2c1559bc467243c97b0483bfa6ad8a247c93d4df0000431cd1f8e30c19'
PLAN = '1bcd037c7c8518bf497247159843946d4d663e6405a91ca8f26847e758464b87'
NAMES = ['graph1070']+['graph1070/'+v for v in ('visible','basic','anchor','shared',
                                                'individual','strong','weak','one','shuffled')]


def transition(coords):
    d = cdist(coords,coords,'sqeuclidean').round(12)
    np.fill_diagonal(d,np.inf)
    k = min(24,len(d)-1)
    assert k>0
    cut = np.partition(d,k-1,axis=1)[:,k-1]
    near = d<=cut[:,None]
    i,j = np.nonzero(near|near.T)
    radius = np.sqrt(np.maximum(cut,.0001))
    w = np.exp(-d[i,j]/(radius[i]*radius[j]))
    return .5*(eye(len(d))+csr_matrix((w/np.bincount(i,w)[i],(i,j)),shape=d.shape))


def walks(p,a,basic,steps=12):
    values = np.concatenate([basic,a[:,:,None],(a*a)[:,:,None]],axis=-1).reshape(len(a),30)
    features = np.zeros((len(a),6,18))
    features[:,:,:3] = basic
    offset = 3
    for i in range(1,steps+1):
        values = p@values
        if i in (1,4,12):
            u = values.reshape(len(a),6,5)
            features[:,:,offset:offset+3] = u[:,:,:3]
            features[:,:,offset+3] = u[:,:,3]-a
            features[:,:,offset+4] = u[:,:,4]-u[:,:,3]**2
            offset += 5
    return features-features.mean(0)


def design(a,b,p,q):
    ranks = .5*(rankdata(q,axis=0)-.5)/len(a)
    adapted = p[:3].mean(0)
    basic = np.stack([adapted-a,adapted-b,adapted-p[[3,5,6]].mean(0)],2)
    both = transition(np.column_stack([ranks,a]))
    full = walks(both,a,basic)
    visible = walks(transition(ranks),a,basic)
    anchor = walks(transition(a),a,basic)
    ix = np.roll(np.arange(len(a)),1)
    shuffled = walks(both[ix][:,ix],a,basic)
    single = full.copy()
    single[:,:,8:] = 0.
    return [full,visible,walks(both,a,basic,0),anchor,full,full,full,full,single,shuffled]


def sensors(sites):
    profiles = read(base.ROOT/'profiles/issued.json')
    queries = {}
    for site,people in sites.items():
        _,x,ids = old.previous.inputs(people)
        name = site+'.npz'
        with np.load(checked(base.ROOT/'profiles'/name,profiles['files'][name])) as f:
            np.testing.assert_array_equal(ids,f['ids'])
            np.testing.assert_array_equal(np.cumsum(list(map(len,x))),f['ends'])
        queries[site] = dict(zip(people,x,strict=True))
    return queries


def issue(root,pin):
    check(__debug__,'Require assertions')
    checked(Path('docs/protein1070_plan.md'),PLAN)
    old.net.frozen(root,'issue',pin)
    checked(ROOT/'issued.json',PARENT)
    reader = bank.base.reader()
    sites = bank.source.site_map()
    queries = sensors(sites)
    files,folds = {},[]
    for i in range(3):
        pair,allowed,expected,blocks = base.profiles(sites,i)
        stats = np.zeros((10,4,6,19,19))
        for j,site in enumerate(allowed):
            for key,a,b,p in blocks(site):
                y = bank.base.targets(reader,allowed,site,key)-a
                for k,x in enumerate(design(a,b,p,queries[site][key])):
                    stats[k,j] += base.moments(x,y)/len(sites[site])
        np.testing.assert_allclose(stats[:,:,:,0,0].sum(2),np.tile(expected,(10,1)),atol=2.e-13,rtol=0.)
        weights = np.stack([base.solve(z,k) for k,z in enumerate(stats)])
        name = f'fit{i}.npz'
        files[name] = bank.save(root/name,stats=stats,weights=weights)
        folds.append(dict(pair=pair,allowed=allowed))
        for site in pair:
            forecasts = []
            for key,a,b,p in blocks(site):
                columns = design(a,b,p,queries[site][key])
                pred = [a+np.einsum('nmd,md->nm',x,w) for x,w in zip(columns,weights,strict=True)]
                forecasts.append(np.stack([old.net.twin.project(z) for z in pred]))
            name = site+'.npz'
            with np.load(base.ROOT/'profiles'/name) as f:
                files[name] = bank.save(root/name,ends=f['ends'],ids=f['ids'],pred=np.concatenate(forecasts,1))
            print(site,len(forecasts),flush=True)
    old.net.frozen(root,'issue',pin)
    print(write(root/'issued.json',dict(study=1070,parent=PARENT,plan=PLAN,lock=pin,files=files,
                                         folds=folds,names=NAMES)),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]),sys.argv[2])
