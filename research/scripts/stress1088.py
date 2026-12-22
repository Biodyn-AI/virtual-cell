"""Recompute plate errors and compare the nominees with all two-method grids."""
import itertools
import json
from pathlib import Path
import sys
import numpy as np


def cross_losses(pred,y):
    mask=np.isfinite(y)
    if mask.sum(1).min()==0 or not np.isfinite(pred).all():
        raise ValueError('Missing score')
    r=np.where(mask,pred-y,0.).transpose(1,0,2)
    return (r@r.transpose(0,2,1))/mask.sum(1)[:,None,None]


def mixture_grid(names,trial):
    base=[i for i,k in enumerate(names) if k!=trial]
    rows=list(np.eye(len(names))[base])
    labels=[names[i] for i in base]
    for i,j in itertools.combinations(base,2):
        for k in range(1,10):
            z=np.zeros(len(names))
            z[i],z[j]=k/10,(10-k)/10
            rows.append(z)
            labels.append(f'{names[i]} {k*10}% + {names[j]} {100-k*10}%')
    return labels,np.asarray(rows)


def retrieval(y,p,center):
    keep=np.isfinite(y).all(0)
    if len(y)<2 or keep.sum()<2:
        return None
    def normalized(z):
        f=z[:,keep]
        if center:
            f=f-f.mean(axis=0)
        f=f-f.mean(axis=1,keepdims=True)
        return f/np.maximum(np.linalg.norm(f,axis=1,keepdims=True),1.e-12)
    similarity=normalized(p)@normalized(y).T
    hits=similarity>=similarity.max(axis=1,keepdims=True)-1.e-10
    return (hits.diagonal()/hits.sum(axis=1)).mean()


def stress(names,trial,blocks):
    labels,w=mixture_grid(names,trial)
    i=names.index(trial)
    def summarize(matrix):
        avg=matrix.mean(0)
        return np.r_[avg[i,i],((w@avg)*w).sum(1)]
    def gain(x):
        return 100*(1.-x[...,0]/x[...,1:].min(-1))
    by_plate=np.stack([summarize(loss) for _,loss in blocks])
    mean=by_plate.mean(0)
    best=mean[1:].argmin()
    omitted=gain((by_plate.sum(0)-by_plate)/(len(blocks)-1))
    drug_gains=[]
    for drug in np.unique(np.concatenate([d for d,_ in blocks])):
        subsets=[loss[d!=drug] for d,loss in blocks]
        if all(len(x)>0 for x in subsets):
            drug_gains.append(gain(np.mean([summarize(x) for x in subsets],axis=0)))
    rng=np.random.default_rng(1088)
    draws=[]
    for _ in range(32):
        counts=rng.multinomial(len(blocks),np.full(len(blocks),1/len(blocks)),size=512)
        draws.append(gain(counts@by_plate))
    return dict(nominee=trial,trial_error=mean[0],controls=len(w),best=labels[best],
                best_error=mean[1+best],gain_pct=gain(mean),sensitivity_975=np.quantile(
                    np.concatenate(draws),[.0125,.9875]).tolist(),
                plates_won=int((omitted>0).sum()),omitted_plates=omitted.tolist(),
                drugs_kept=len(drug_gains),drugs_won=int((np.array(drug_gains)>0).sum()),
                drug_range=[min(drug_gains),max(drug_gains)])


def run(root):
    source=json.loads(Path('results/atlas1086.json').read_text())
    shards=sorted((root/'tahoe').glob('train-*.npz'))
    labels=np.vstack([np.load(x)['labels'] for x in shards])
    changes=np.vstack([np.load(x)['response'] for x in shards])
    trials={'forecast':'nested','exact':'nested','impute':'atlas9'}
    blocks={key:[] for key in trials}
    ranks={key:[] for key in trials}
    error_check=[]
    seen=set()
    for plate,record in source['per_plate'].items():
        with np.load(root/'blocked'/(plate+'.npz')) as f,np.load(root/'atlas'/('new_'+plate+'.npz')) as new:
            train,q,idx=f['train'],f['test'],f['genes'][512:]
            assert set(q).isdisjoint(seen)
            seen.update(q)
            assert (labels[q,4]==plate).all() and (labels[train,4]!=plate).all()
            assert not set(labels[train,0])&set(labels[labels[:,4]==plate,0])
            assert not set(idx)&set(f['genes'][:512])
            exact=np.array([(labels[train,1:4]==row[1:4]).all(1).sum()>=2 for row in labels[q]])
            np.testing.assert_equal(exact,f['exact'])
            for task in trials:
                rows=q[exact] if task=='exact' else q
                y=changes[np.ix_(rows,idx)].astype(float)
                names=list(record[task])
                preds=np.stack([new[k] if task=='impute' or k=='nested' else f['f_'+k] for k in names])
                if task=='exact':
                    preds=preds[:,exact]
                loss=cross_losses(preds,y)
                blocks[task].append((labels[rows,1],loss))
                error_check.extend(abs(loss.mean(0).diagonal()-[record[task][k]['mse'] for k in names]))
                estimates=[]
                for name,p in zip(names,preds,strict=True):
                    valid=labels[rows,0]
                    vals=[]
                    for line in np.unique(valid):
                        mask=valid==line
                        pair=[retrieval(y[mask],p[mask],center) for center in [False,True]]
                        if pair[0] is not None:
                            vals.append(pair)
                    if vals:
                        a,b=np.mean(vals,axis=0)
                        error_check.append(abs(a-record[task][name]['top1']))
                        estimates.append(b)
                    else:
                        assert record[task][name]['top1'] is None
                if estimates:
                    ranks[task].append(estimates)
    assert max(error_check)<1.e-9
    results={'checks':len(error_check),'max_error':max(error_check),'row_count':len(seen)}
    for task,trial in trials.items():
        names=list(source['macro'][task])
        results[task]=stress(names,trial,blocks[task])
        results[task]['centered_retrieval']=dict(zip(names,np.mean(ranks[task],axis=0)))
    print(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    run(Path(sys.argv[1]))
