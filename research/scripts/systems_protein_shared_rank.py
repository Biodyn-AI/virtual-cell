"""Study 1037. Rank expectations under a common reweighting of a donor's references."""
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from scripts import systems_protein_coalitions as m
from scripts.five_expected_rank_run import checked, check, read, write

PLAN = 'b16f41f1b43786079b35bcdaceaa8903d5d7ddd5d67d429b81ccc3973012f706'
NAMES = ['shared1037']+['shared1037/'+k for k in (
    'joint','independent','half','double','reverse','displaced','tight','wide','plug')]
DRAWS = np.random.default_rng(1037).exponential(size=(64,128))


def distance(ref,query):
    counts = np.vstack((ref,query)).astype(float)
    log = np.log1p(counts)
    scaled = (log-log.mean(0))/log.std(0).clip(.3)
    ranks = (rankdata(counts,axis=0)-.5)/len(counts)
    x = np.c_[scaled.clip(-3,3),3*(ranks-.5)]
    return cdist(x[len(ref):],x[:len(ref)],metric='sqeuclidean')


def kernel(squared,k):
    width = np.maximum(.05,np.partition(squared,k-1,axis=1)[:,k-1]/3)
    weights = np.exp((squared.min(1,keepdims=True)-squared)/width[:,None])
    return weights/weights.sum(1,keepdims=True)


def estimates(weights,counts,draws):
    # Contract over all possible reference pairs before projecting back onto queries.
    h = .5*np.sign(counts.astype(float)[:,None]-counts[None,:]).transpose(2,0,1)
    def midranks(w):
        return .5+w@(h@w.mean(0)).T
    joint = np.zeros((len(weights),counts.shape[1]))
    average = np.zeros_like(weights)
    for draw in draws:
        w = weights*draw
        w /= w.sum(1,keepdims=True)
        average += w
        joint += midranks(w)
    return joint/len(draws),midranks(average/len(draws)),midranks(weights)


def predict(x,y,query,anchor):
    dist = distance(x,query)
    joint,independent,plug = estimates(kernel(dist,12),y,DRAWS)
    change = joint-independent
    def adjusted(dx):
        return m.source.project(anchor+dx)
    def alternate(k):
        a,b,_ = estimates(kernel(dist,k),y,DRAWS)
        return adjusted(a-b)
    pred = np.stack([adjusted(change),joint,independent,adjusted(.5*change),adjusted(2*change),
                     adjusted(-change),adjusted(np.roll(change,1,axis=0)),alternate(6),alternate(24),plug])
    check(pred.shape==(10,len(query),6) and np.isfinite(pred).all(),'Predictions')
    np.testing.assert_allclose(pred.mean(1),.5,atol=2.e-13,rtol=0.)
    return pred


def freeze(root,pin):
    check(__debug__,'Enable checks')
    checked(Path('docs/systems_protein_shared_rank_plan.md'),PLAN)
    for line in checked(root/'frozen.sha256',pin).read_text().splitlines():
        sha,name = line.split('  ',1)
        checked(root/name,sha)
        checked(Path(name).relative_to('repo'),sha)


def issue(root,pin):
    freeze(root,pin)
    anchor = read(checked(m.START/'issued.json',m.CENTER))
    check(anchor['names'][0]=='orderflow991' and anchor['study']==991,'Reference forecast')
    sites = m.source.site_map()
    files = {}
    total = 0
    for i,(site,people) in enumerate(sites.items()):
        pair = i//2
        origin = m.START/str(pair)
        receipt = read(checked(origin/'issued.json',anchor['pairs'][pair]))
        check(site in receipt['pair'] and receipt['pair']==list(m.base.PAIRS[pair])
              and set(receipt['allowed'])==set(sites)-set(receipt['pair'])
              and receipt['names']==anchor['names'],'Excluded sites')
        blocks,keys = [],[]
        for person,sha in people.items():
            name = person+'.npz'
            with np.load(checked(m.prior.BANK/'inputs'/name,sha)) as cells, \
                 np.load(checked(origin/name,receipt['files'][name])) as earlier:
                check(set(cells)=={'x','y','ids','query','reference_ids'},'Visible packet only')
                ids = cells['ids']
                check(not np.intersect1d(ids,cells['reference_ids']).size,'Reused example')
                np.testing.assert_array_equal(ids,earlier['ids'])
                x,y = cells['x'],cells['y']
                check(x.shape==(128,5) and y.shape==(128,6),'Paired cell count')
                blocks.append(predict(x,y,cells['query'],earlier['pred'][0]))
                keys.append(ids)
        name = site+'.npz'
        ids = np.concatenate(keys)
        files[name] = m.save(root/name,ids=ids,ends=np.cumsum(list(map(len,keys))),
                             pred=np.concatenate(blocks,axis=1))
        total += len(ids)
        print(site,len(people),len(ids),flush=True)
    check(total==107323 and sum(map(len,sites.values()))==140,'Historical roster')
    freeze(root,pin)
    note = dict(study=1037,names=NAMES,lock=pin,plan=PLAN,anchor=m.CENTER,
                prior=m.prior.MANIFEST,files=files)
    print('Issued',write(root/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(Path(sys.argv[1]),sys.argv[2])
