"""913. Detect marker dependence with explicit cross-marker statistics."""
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from scripts import systems_cd4_dependence as old
from scripts.systems_cd4_dependence import inputs,SITES,check,visible,split,grid,MASKS

PLAN = 'c678767f268fc1286309f387be4793ed2ab0b52f46fd4c2dd797854445eb60ba'
PROTO = 'docs/systems_cd4_interaction_plan.md'


def joint(v,mask):
    # All products are computed after any substitution, never carried over.
    columns = [v]
    for u in (v[:,:6]-.5,v[:,6:12]):
        for i in mask:
            for j in range(6):
                if j not in mask:
                    a,b = u[:,i],u[:,j]
                    columns.extend((a*b,a+b,abs(a-b)))
    return np.column_stack(columns)


class Compatibility:
    def __init__(self,learner,mask):
        self.learner = learner
        self.mask = mask

    def decision_function(self,v):
        return self.learner.decision_function(joint(v,self.mask))


def fit_mask(blocks,train,test,mask,seed):
    check(sorted([*train,*test])==list(range(len(blocks))) and len(test)>0,'Person overlap')
    sizes = [len(blocks[j]) for j in train]
    x = np.vstack([blocks[j] for j in train])
    other = old.swap(x,old.reassign(sizes,np.random.default_rng(seed)),mask)
    learner = HistGradientBoostingClassifier(max_iter=52,max_leaf_nodes=15,min_samples_leaf=55,
              l2_regularization=1.5,learning_rate=.1,early_stopping=False,random_state=seed)
    learner.fit(joint(np.vstack([x,other]),mask),np.repeat([1,0],len(x)))
    return Compatibility(learner,mask)


def compute(site,blocks):
    matrices = [np.full((len(x),37),np.nan) for x in blocks]
    folds = []
    area = np.full((len(blocks),7),np.nan)
    constant = []
    for k in range(3):
        train,test = split(len(blocks),k)
        for h,mask in enumerate(MASKS):
            seed = 90900+SITES.index(site)*100+10*k+h
            model = fit_mask(blocks,train,test,mask,seed)
            spread = []
            for i in test:
                v = blocks[i]
                matrices[i][:,h] = model.decision_function(v)
                rng = np.random.default_rng([913,seed,i])
                changed = old.swap(v,old.reassign([len(v)],rng),mask)
                scores = np.r_[matrices[i][:,h],model.decision_function(changed)]
                area[i,h] = roc_auc_score(np.repeat([1,0],len(v)),scores)
                spread.append(np.ptp(scores))
                if h<6:
                    matrices[i][:,7+5*h:12+5*h] = grid(model,v,h)
            if max(spread)==0.:
                constant.append([k,h])
        folds.append(dict(train=train.tolist(),test=test.tolist()))
    check(all(np.isfinite(v).all() for v in matrices),'Missing summary')
    return matrices,folds,area,constant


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
        matrices,folds,area,constant = compute(site,blocks)
        query = np.vstack([z[128:] for z in matrices])
        path = root/(site+'.npz')
        check(query.shape==(len(ids),37) and lock==program(root),'Incomplete or changed')
        with path.open('xb') as f:
            np.savez(f,query=query,reference=np.stack([z[:128] for z in matrices]),
                     ids=ids,ends=ends,ref=ref,area=area)
        note = dict(study=913,site=site,lock=lock,plan=PLAN,folds=folds,file=inputs.sha(path),
                    queries=len(ids),people=len(x),constant=constant,mean_auc=area.mean(0).tolist())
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
    print(inputs.write(root/'issued.json',dict(study=913,plan=PLAN,lock=lock,sites=records)),flush=True)


if __name__=='__main__':
    folder = Path(sys.argv[1])
    if sys.argv[2]=='seal':
        seal(folder,sys.argv[3:])
    else:
        issue(folder,int(sys.argv[2]))
