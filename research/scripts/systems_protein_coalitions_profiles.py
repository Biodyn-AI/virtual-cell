"""1031. Decompose a protein forecast by conditioning on observed subsets."""
from itertools import combinations
from math import comb
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata

from scripts import systems_protein_recalibration as previous
from scripts.five_expected_rank_run import checked,check,write

prior = previous.prior
PLAN = '9b72fa403ce00bb398fbd030353e1168e0e1097d34c71d0392501a022d1b7c64'
METHODS = {146:'sweep_direct',150:'schedule_direct',154:'cumulative_direct',
           181:'regret_local',96:'cohort_dpt_adjusted',53:'range_shared'}


def program(root):
    checked(prior.REPO/'docs/systems_protein_coalitions_plan.md',PLAN)
    return previous.net.program(root)


def bins(query):
    check(query.ndim==2 and query.shape[1]==5 and len(query)>1 and np.isfinite(query).all(),'Counts')
    ranks = (rankdata(query,axis=0)-.5)/len(query)
    return np.stack([(m*ranks).astype(np.int16) for m in (3,6)])


def condition(group,pred):
    """Vectorize the literal equality mask via a base-six label for each subset."""
    check(group.shape==(len(pred),5) and group.min()>=0 and group.max()<6,'Bins')
    powers = group*(6**np.arange(5))
    values = np.empty((32,*pred.shape))
    for mask in range(32):
        key = powers@((mask>>np.arange(5))&1)
        _,index,count = np.unique(key,return_inverse=True,return_counts=True)
        totals = np.zeros((len(count),pred.shape[1]))
        np.add.at(totals,index,pred)
        values[mask] = (totals/count[:,None])[index]
    return values


def contrast():
    """Order-two Shapley–Taylor weights on the subset mean table."""
    a = np.zeros((15,32))
    for i in range(5):
        a[i,[0,1<<i]] = [-1.,1.]
    for k,(i,j) in enumerate(combinations(range(5),2),5):
        left,right = 1<<i,1<<j
        for subset in range(32):
            if subset&(left|right):
                continue
            weight = 2/(5*comb(4,subset.bit_count()))
            a[k,[subset,subset|left,subset|right,subset|left|right]] += weight*np.array([1.,-1.,-1.,1.])
    return a


CONTRAST = contrast()


def split(group,pred):
    v = condition(group,pred)
    effects = np.empty((16,*pred.shape))
    effects[:15] = (CONTRAST@v.reshape(32,-1)).reshape(15,*pred.shape)
    effects[-1] = pred-v[-1]
    return effects


def build(root):
    lock = program(root)
    folder = root/'profiles'
    folder.mkdir()
    files = {}
    for site,people in previous.source.site_map().items():
        ids,panels = [],[]
        for key,pin in people.items():
            with np.load(checked(prior.BANK/'inputs'/(key+'.npz'),pin)) as f:
                check(not np.intersect1d(f['reference_ids'],f['ids']).size,'Duplicate cell')
                block = bins(f['query'])
                check(block.shape==(2,len(f['ids']),5),'Query shape')
                ids.append(f['ids'])
                panels.append(block)
        name = site+'.npz'
        files[name] = previous.save(folder/name,ids=np.concatenate(ids),ends=np.cumsum(list(map(len,ids))),
                                    groups=np.concatenate(panels,axis=1))
        print(site,sum(map(len,ids)),flush=True)
    check(lock==program(root),'Source changed')
    return write(folder/'issued.json',dict(study=1031,source=prior.MANIFEST,lock=lock,
                 plan=PLAN,resolutions=[3,6],files=files))


if __name__=='__main__':
    print(build(Path(sys.argv[1])))
