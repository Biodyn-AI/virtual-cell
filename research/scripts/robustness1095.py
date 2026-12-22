"""Audit masked expression policies, retrieval direction and matched priors."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts.stress1088 import cross_losses,stress


def retrieval_pair(y,p):
    keep=np.isfinite(y).all(0)
    if len(y)<2 or keep.sum()<2:
        return None
    def unit(v):
        x=v[:,keep]
        x=x-x.mean(1,keepdims=True)
        return x/np.linalg.norm(x,axis=1,keepdims=True).clip(1.e-12)
    similarity=unit(p)@unit(y).T
    def rate(matrix):
        hits=matrix>=matrix.max(1,keepdims=True)-1.e-10
        return np.mean(hits.diagonal()/hits.sum(1))
    return np.array([rate(similarity),rate(similarity.T)])


def controls(saved):
    methods={k:v for k,v in saved.items() if not k.startswith('common_')}
    shift=methods['smooth1092']-methods['fixed_complete']
    for suffix in ('complete','without_atlas','without_creeds','training_only'):
        matched=.3*saved['smooth']+.7*(.5*saved['kernel']+.25*saved['prior_'+suffix]
                                           +.125*(saved['ridge']+saved['smooth']))
        np.testing.assert_allclose(matched,methods['fixed_'+suffix]+shift,atol=1.e-12)
        if suffix!='complete':
            methods['smooth_'+suffix]=matched
    return methods


def run(root):
    sources=sorted((root/'tahoe').glob('train-*.npz'))
    labels=np.vstack([np.load(x)['labels'] for x in sources])
    changes=np.vstack([np.load(x)['response'] for x in sources])
    checkpoint=json.loads(Path('results/mask1092_checkpoint.json').read_text())
    registered=json.loads(Path('results/mask1092.json').read_text())
    panels,blocks,records=[],[],{}
    for plate,original in registered['per_plate'].items():
        with np.load(root/'blocked'/(plate+'.npz')) as file:
            ids,genes=file['test'],file['genes']
        panels.append(set(genes[512:]))
        x=changes[np.ix_(ids,genes[:512])]
        y=changes[np.ix_(ids,genes[512:])].astype(float)
        visible=np.isfinite(x).sum(1)
        with np.load(root/'individual'/(plate+'.npz')) as file:
            bank=controls(file)
        names=list(bank)
        losses=cross_losses(np.stack(list(bank.values())),y)
        blocks.append((labels[ids,1],losses))
        counts,rank=[],[]
        for line in np.unique(labels[ids,0]):
            rows=labels[ids,0]==line
            drug=labels[ids[rows],1]
            counts.append(int((np.equal.outer(drug,drug).sum(1)>1).sum()))
            values=[retrieval_pair(y[rows],p[rows]) for p in bank.values()]
            if values[0] is not None:
                rank.append(values)
        means=losses.mean(0).diagonal()
        rates=np.mean(rank,axis=0)
        for k,r in original.items():
            if k in names:
                np.testing.assert_allclose([r['mse'],r['top1']],[means[names.index(k)],rates[names.index(k),0]],atol=1.e-11)
        records[plate]=dict(n=len(y),incomplete=int((visible<512).sum()),minimum=int(visible.min()),
                            multiple_doses=sum(counts),hidden_available=float(np.isfinite(y).mean()),
                            retrieval=dict(zip(names,rates.tolist())),mse=dict(zip(names,means)))
    summary=dict(registered_inputs=len(checkpoint['visible']),distinct_hidden=len(set.union(*panels)),
                 common_hidden=len(set.intersection(*panels)),total=sum(v['n'] for v in records.values()),
                 min_available=min(r['minimum'] for r in records.values()),
                 incomplete=sum(v['incomplete'] for v in records.values()),
                 multiple_doses=sum(v['multiple_doses'] for v in records.values()))
    scores={}
    for name in names:
        mse=np.array([v['mse'][name] for v in records.values()])
        high=np.array([p in {'7','8'} for p in records])
        scores[name]=dict(mse=mse.mean(),other=mse[~high].mean(),
                          fraction_7_8=mse[high].sum()/mse.sum(),
                          retrieval=np.mean([v['retrieval'][name] for v in records.values()],axis=0).tolist())
    smaller=names.index('smooth_without_atlas')
    original_field=stress(names[:smaller],'smooth1092',[(d,l[:,:smaller,:smaller]) for d,l in blocks])
    checks={k:stress(names,k,blocks) for k in ['fixed_complete','smooth1092']}
    print(json.dumps(dict(summary=summary,mean=scores,same_inputs=original_field,updated=checks,
                          per_plate=records),indent=2,allow_nan=False))


if __name__=='__main__':
    run(Path(sys.argv[1]))
