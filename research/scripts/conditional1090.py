"""Fit masked RNA recovery by calibration on doubly excluded internal folds."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.distance import cdist
from scripts.atlas1086 import kernel_model
from scripts.response1079 import choose
from scripts.response1083 import split, score
from scripts.stress1088 import cross_losses, stress


def load_query(columns,record):
    if set(columns)!=set(record) or len(columns)!=len(record):
        raise ValueError('Provide exactly the named visible RNA panel')
    query=np.asarray([[record[k] for k in columns]],dtype=float)
    if query.shape!=(1,len(columns)) or not np.isfinite(query).all():
        raise ValueError('Expect one finite log2 change per symbol')
    return query


def folds(labels):
    panels=np.unique(labels[:,4])
    for block in np.array_split(panels,3):
        q=np.flatnonzero(np.isin(labels[:,4],block))
        tr=np.flatnonzero(~np.isin(labels[:,0],labels[q,0]))
        if not len(tr) or not len(q):
            raise ValueError('Insufficient independent source panels')
        yield tr,q


def experts(a,b,q):
    # Neighbor indices use the visible panel exclusively.
    dist=cdist(q,a)
    near=np.argsort(dist,axis=1,kind='stable')[:,:20]
    predictions=[b[near[:,:k]].mean(axis=1) for k in (1,5,20)]
    norm=np.maximum(np.linalg.norm(a,axis=1),1.e-10)
    r=np.maximum(np.linalg.norm(q,axis=1),1.e-10)
    cos=(q/r[:,None])@(a/norm[:,None]).T
    directions=np.argsort(-cos,axis=1,kind='stable')[:,:10]
    scales=(r[:,None]/norm[directions]).clip(.25,4)
    predictions.append((b[directions]*scales[:,:,None]).mean(1))
    gram=a.T@a
    penalty=.5*np.trace(gram)/a.shape[1]
    predictions.append(q@np.linalg.solve(gram+max(penalty,1.e-10)*np.eye(a.shape[1]),a.T@b))
    predictions.append(kernel_model(a,b,q))
    basic=np.stack(predictions,axis=2)
    support=cos.max(1)
    strength=np.log(r/np.median(norm)).clip(-2,2)
    return np.concatenate([basic,basic*support[:,None,None],basic*strength[:,None,None]],axis=2)


def fit(a,b,labels):
    gram=np.zeros((18,18))
    rhs=np.zeros(18)
    for tr,q in folds(labels):
        design=experts(a[tr],b[tr],a[q]).reshape(-1,18)
        gram+=design.T@design/len(design)
        rhs+=design.T@b[q].ravel()/len(design)
    masks={'global1090':np.arange(6),'local_no_kernel':np.flatnonzero(np.arange(18)%6!=5),
           'local1090':np.arange(18)}
    weights={}
    for name,i in masks.items():
        w=np.zeros(18)
        penalty=.002*np.trace(gram)/18
        w[i]=np.linalg.solve(gram[np.ix_(i,i)]+penalty*np.eye(len(i)),rhs[i])
        weights[name]=w
    return weights


def estimate(a,b,labels,q):
    weights=fit(a,b,labels)
    design=experts(a,b,q)
    pred={k:design@w for k,w in weights.items()}
    for j,key in [(0,'nearest1'),(2,'nearest20'),(3,'direction10')]:
        pred[key]=design[:,:,j]
    return pred,weights


def run(root):
    folder=root/'local'
    folder.mkdir(exist_ok=True)
    files=sorted((root/'tahoe').glob('train-*.npz'))
    labels=np.vstack([np.load(x)['labels'] for x in files])
    matrix=np.vstack([np.load(x)['response'] for x in files])
    records=json.loads(Path('results/atlas1086.json').read_text())
    rows,blocks={},[]
    for plate,prior in records['per_plate'].items():
        tr,q,_=split(labels,plate)
        with np.load(root/'blocked'/(plate+'.npz')) as file:
            np.testing.assert_equal(file['train'],tr)
            np.testing.assert_equal(file['test'],q)
            genes=file['genes']
        v=matrix[np.ix_(q,genes[:512])].astype(float)
        keep=np.isfinite(v).all(0)
        a=matrix[np.ix_(tr,genes[:512][keep])].astype(float)
        b=matrix[np.ix_(tr,genes[512:])].astype(float)
        predictions,weights=estimate(a,b,labels[tr],v[:,keep])
        np.savez_compressed(folder/(plate+'.npz'),**predictions,**{'w_'+k:w for k,w in weights.items()})
        with np.load(root/'atlas'/('new_'+plate+'.npz')) as saved:
            bank={k:saved[k] for k in prior['impute']}
        bank.update(predictions)
        y=matrix[np.ix_(q,genes[512:])].astype(float)
        rows[plate]={k:score(y,p,labels[q,0]) for k,p in bank.items()}
        for k,r in prior['impute'].items():
            assert rows[plate][k]==r
        blocks.append((labels[q,1],cross_losses(np.stack(list(bank.values())),y)))
        print(plate,flush=True,file=sys.stderr)
    summary=stress(list(bank),'local1090',blocks)
    mean={k:{field:np.mean([r[k][field] for r in rows.values() if r[k][field] is not None])
             for field in ['mse','top1']} for k in bank}
    print(json.dumps(dict(summary=summary,mean=mean,per_plate=rows),indent=2,allow_nan=False))


def infer(model,record):
    with np.load(model,allow_pickle=False) as f:
        v=load_query(f['visible'],record)
        y=experts(f['a'],f['b'],v)@f['weights']
        return dict(zip(f['hidden'].tolist(),y[0].tolist()))


def export(root):
    files=sorted((root/'tahoe').glob('train-*.npz'))
    labels=np.vstack([np.load(x)['labels'] for x in files])
    matrix=np.vstack([np.load(x)['response'] for x in files])
    names=np.array(pq.read_table(root/'acquisition/gene_metadata.parquet',columns=['gene_symbol']).column(0).to_pylist())
    hashes=np.array([int(hashlib.sha256(g.encode()).hexdigest()[:14],16) for g in names])
    genes=choose(np.isfinite(matrix).sum(0),hashes)
    a,b=np.split(matrix[:,genes].astype(float),2,axis=1)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    weights=fit(a,b,labels)['local1090']
    path=root/'masked_rna_1090.npz'
    np.savez_compressed(path,visible=names[genes[:512]],hidden=names[genes[512:]],a=a,b=b,weights=weights)
    # Probe transport with a synthetic vector. This is a parity test only.
    v=np.random.default_rng(1090).normal(size=(1,512))
    query=dict(reversed(list(zip(names[genes[:512]],v[0]))))
    expected=experts(a,b,v)@weights
    actual=infer(path,query)
    np.testing.assert_allclose(list(actual.values()),expected[0],rtol=0.,atol=1.e-12)
    print(json.dumps(dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size,
                          trained=len(a),visible=list(query),hidden=list(actual)),indent=2))


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='predict':
        print(json.dumps(infer(Path(sys.argv[2]),json.loads(Path(sys.argv[3]).read_text())),allow_nan=False))
    else:
        {'score':run,'export':export}[mode](Path(sys.argv[2]))
