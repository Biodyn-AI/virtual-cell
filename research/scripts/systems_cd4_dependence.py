"""909. Estimate marker compatibility by contrasting true cells and within-person swaps."""
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from scripts import systems_protein_cd8_inputs as inputs
from scripts.systems_protein_cd8_inputs import SITES,check

PLAN = '5d2a6b51358d6125a0091b79932cd301b8e4aa8d3e49813e08d4245ad08f57f1'
PROTO = 'docs/systems_cd4_dependence_plan.md'
MASKS = [(i,) for i in range(6)]+[(0,5)]
GRID = 16


def visible(x):
    logs = np.log1p(x.astype(float))
    z = (logs-logs.mean(0))/logs.std(0).clip(.15)
    return np.column_stack([inputs.ranks(x),z,logs])


def split(n,k):
    check(0<=k<3 and n>=3,'Invalid fold')
    train = np.flatnonzero(np.arange(n)%3!=k)
    return train,np.flatnonzero(np.arange(n)%3==k)


def reassign(sizes,rng):
    # A random cycle in each block forbids self-pairing, including in the tails.
    index = np.empty(sum(sizes),int)
    offset = 0
    for n in sizes:
        cycle = offset+rng.permutation(n)
        index[cycle] = np.roll(cycle,1)
        offset += n
    check((index!=np.arange(len(index))).all(),'Self-pairing')
    return index


def columns(mask):
    return [j+i for i in (0,6,12) for j in mask]


def swap(x,index,mask):
    other = x.copy()
    cols = columns(mask)
    other[:,cols] = x[np.ix_(index,cols)]
    return other


def fit_mask(blocks,train,test,mask,seed):
    check(sorted([*train,*test])==list(range(len(blocks))) and len(test)>0,'Person overlap')
    sizes = [len(blocks[j]) for j in train]
    x = np.vstack([blocks[j] for j in train])
    other = swap(x,reassign(sizes,np.random.default_rng(seed)),mask)
    learner = HistGradientBoostingClassifier(max_iter=52,max_leaf_nodes=15,min_samples_leaf=55,
              l2_regularization=1.5,learning_rate=.1,early_stopping=False,random_state=seed)
    return learner.fit(np.vstack([x,other]),np.repeat([1,0],len(x)))


def summarize(observed,grid_ranks,z,odds):
    w = np.exp(odds.clip(-5.,5.))
    w /= w.sum(1,keepdims=True)
    mean = w@grid_ranks
    sd = np.sqrt((w*(grid_ranks-mean[:,None])**2).sum(1))
    below = (grid_ranks<observed[:,None])+.5*(grid_ranks==observed[:,None])
    return np.column_stack([mean,observed-mean,sd,(w*below).sum(1),w@z])


def grid(model,v,j):
    # The proposal distribution is the within-person marginal of this marker.
    ix = np.argsort(v[:,j],kind='stable')[((np.arange(GRID)+.5)*len(v)/GRID).astype(int)]
    cases = np.repeat(v,GRID,axis=0)
    cols = columns((j,))
    cases[:,cols] = np.tile(v[np.ix_(ix,cols)],(len(v),1))
    odds = model.decision_function(cases).reshape(len(v),GRID)
    return summarize(v[:,j],v[ix,j],v[ix,j+6],odds)


def compute(site,blocks):
    matrices = [np.full((len(x),37),np.nan) for x in blocks]
    prior_mass = []
    for k in range(3):
        train,test = split(len(blocks),k)
        for h,mask in enumerate(MASKS):
            seed = 90900+SITES.index(site)*100+10*k+h
            model = fit_mask(blocks,train,test,mask,seed)
            for i in test:
                v = blocks[i]
                matrices[i][:,h] = model.decision_function(v)
                if h<6:
                    matrices[i][:,7+5*h:12+5*h] = grid(model,v,h)
        prior_mass.append(dict(train=train.tolist(),test=test.tolist()))
    check(all(np.isfinite(v).all() for v in matrices),'Missing summary')
    return matrices,prior_mass


def program(root):
    listing = root/'program.sha256'
    paths = {r[66:]:r[:64] for r in listing.read_text().splitlines()}
    check(__debug__ and paths[PROTO]==PLAN and
          all(inputs.sha(inputs.REPO/k)==v==inputs.sha(root/'repo'/k) for k,v in paths.items()),'Source changed')
    return inputs.sha(listing)


def issue(root,index):
    lock = program(root)
    for site in SITES[index::3]:
        start = time.monotonic()
        # The authenticated loader also returns older forecasts and reference CD4.
        # Only the six visible measurements enter this stage.
        x,_,q,ids,ends,_,ref = inputs.cohort(site)
        blocks = [visible(np.vstack([a,u])) for a,u in zip(x,q,strict=True)]
        matrices,folds = compute(site,blocks)
        query = np.vstack([z[128:] for z in matrices])
        path = root/(site+'.npz')
        check(query.shape==(len(ids),37) and lock==program(root),'Incomplete or changed')
        with path.open('xb') as f:
            np.savez(f,query=query,reference=np.stack([z[:128] for z in matrices]),
                     ids=ids,ends=ends,ref=ref)
        note = dict(study=909,site=site,lock=lock,plan=PLAN,folds=folds,file=inputs.sha(path),
                    queries=len(ids),people=len(x),mean_log_odds=query[:,:7].mean(0).tolist())
        print(site,inputs.write(root/(site+'.json'),note),round(time.monotonic()-start,2),flush=True)


def seal(root,pins):
    check(len(pins)==len(SITES),'Missing lab')
    lock = program(root)
    records = {}
    for site,pin in zip(SITES,pins,strict=True):
        note = inputs.read(root/(site+'.json'),pin)
        check(note['site']==site and note['lock']==lock and note['plan']==PLAN,'Wrong receipt')
        inputs.checked(root/(site+'.npz'),note['file'])
        records[site] = note
    check(sum(v['queries'] for v in records.values())==107323,'Missing queries')
    print(inputs.write(root/'issued.json',dict(study=909,plan=PLAN,lock=lock,sites=records)),flush=True)


if __name__=='__main__':
    folder = Path(sys.argv[1])
    if sys.argv[2]=='seal':
        seal(folder,sys.argv[3:])
    else:
        issue(folder,int(sys.argv[2]))
