"""Fit masked RNA recovery with a separate posterior for each input pattern."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pyarrow.parquet as pq
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scripts.response1079 import choose,moment,signatures
from scripts.response1083 import split,score,aggregate
from scripts.stress1088 import cross_losses,stress
from scripts.inventory1082 import families
from scripts.atlas1086 import shared


def factors(x,external,atlas):
    main=moment(x,np.arange(len(x)))
    priors={'complete':.7*main+.2*external+.1*atlas,
            'without_atlas':.8*main+.2*external,
            'without_creeds':.9*main+.1*atlas,
            'training_only':main}
    projections={}
    for name,cov in priors.items():
        values,basis=np.linalg.eigh(cov)
        noise=max(values[:-24].mean(),1.e-10)
        projections[name]=basis[:,-24:]*np.sqrt((values[-24:]/noise-1).clip(0))
    return projections


def kernel_fit(a,b):
    norm=np.maximum(np.linalg.norm(a,axis=1),1.e-9)
    scale=np.median(norm)
    size=np.log1p(norm/scale)
    direction=a/norm[:,None]
    gram=np.exp(direction@direction.T-1.-.5*(size[:,None]-size)**2)
    return solve(gram+.2*np.eye(len(a)),b,assume_a='pos'),size,scale


def recover(a,b,q,prior,trained=None):
    coeff,size,scale=kernel_fit(a,b) if trained is None else trained
    n,h=q.shape
    if np.isinf(q).any() or np.any(~np.isfinite(q).any(1)):
        raise ValueError('Require finite visible RNA values or explicit missing coordinates')
    masks,assign=np.unique(np.isfinite(q),axis=0,return_inverse=True)
    gram=a.T@a
    penalty=.5*np.trace(gram)/h
    mapping=a.T@b
    output={}
    for i,mask in enumerate(masks):
        use=assign==i
        x=a[:,mask]
        v=q[use][:,mask]
        g=gram[np.ix_(mask,mask)]+penalty*np.eye(mask.sum())
        model={'ridge':solve(g,v.T,assume_a='pos').T@mapping[mask]}
        norm=np.maximum(np.linalg.norm(x,axis=1),1.e-9)
        length=np.maximum(np.linalg.norm(v,axis=1),1.e-9)
        cos=(v/length[:,None])@(x/norm[:,None]).T
        radius=np.log1p(length*np.sqrt(h/mask.sum())/scale)
        model['kernel']=np.exp(cos-1.-.5*(radius[:,None]-size)**2)@coeff
        dist=cdist(v,x,'sqeuclidean')
        near=np.argsort(dist,axis=1,kind='stable')[:,:20]
        model['nearest']=b[near[:,:5]].mean(1)
        # When neighbors disagree in visible RNA, spread the weights more evenly.
        local=x[near]
        spread=np.var(local,axis=1).sum(1)
        d=np.take_along_axis(dist,near,axis=1)
        w=np.exp(-(d-d[:,[0]])/np.maximum(spread[:,None],1.e-10))
        model['smooth']=np.einsum('nk,nkj->nj',w/w.sum(1,keepdims=True),b[near])
        for name,f in prior.items():
            basis=f[:h][mask]
            pred=(v@basis)@np.linalg.solve(np.eye(24)+basis.T@basis,f[h:].T)
            model['prior_'+name]=pred
            def combine(neighbor):
                return .5*model['kernel']+.25*pred+.125*(neighbor+model['ridge'])
            blend=combine(model['nearest'])
            model['blend_'+name]=blend
            model['fixed_'+name]=.3*model['nearest']+.7*blend
            if name=='complete':
                model['smooth1092']=.3*model['smooth']+.7*combine(model['smooth'])
        for name,z in model.items():
            if name not in output:
                output[name]=np.empty((n,b.shape[1]))
            output[name][use]=z
    return output


def context(root):
    folder=root/'atlas'
    atlas={}
    for name,meta in json.loads((folder/'sources.json').read_text()).items():
        atlas.setdefault(meta['team'],[]).append(np.load(folder/Path(name).with_suffix('.npz'))['x'])
    panel=np.load(folder/'panels.npy')
    teams=[np.vstack(values) for values in atlas.values()]
    sources=root/'acquisition'
    names=np.array(pq.read_table(sources/'gene_metadata.parquet',columns=['gene_symbol']).column(0).to_pylist())
    recs=json.loads((sources/'single_drug_perturbations-v1.0.json').read_text())
    aux,groups=signatures(recs,names)
    components,_=families([r for r in recs if r['organism']=='human'])
    groups=np.array([components[k] for k in groups])
    files=sorted((root/'tahoe').glob('train-*.npz'))
    labels=np.vstack([np.load(x)['labels'] for x in files])
    matrix=np.vstack([np.load(x)['response'] for x in files])
    def fit(tr,genes):
        idx=np.searchsorted(panel,genes)
        np.testing.assert_equal(panel[idx],genes)
        x=matrix[np.ix_(tr,genes)].astype(float)
        return x[:,:512],x[:,512:],factors(x,moment(aux[:,genes].astype(float),groups),shared(teams,idx))
    return labels,matrix,names,fit


def run(root):
    labels,matrix,_,fit=context(root)
    rows,blocks={},[]
    folder=root/'individual'
    folder.mkdir(exist_ok=True)
    for plate in sorted(np.unique(labels[:,4]),key=int):
        tr,q,_=split(labels,plate)
        with np.load(root/'blocked'/(plate+'.npz')) as file:
            np.testing.assert_equal(file['train'],tr)
            np.testing.assert_equal(file['test'],q)
            genes=file['genes']
        a,b,prior=fit(tr,genes)
        visible=matrix[np.ix_(q,genes[:512])].astype(float)
        trained=kernel_fit(a,b)
        forecasts=recover(a,b,visible,prior,trained)
        # Reapply the intersection rule with the same model to isolate the input change.
        common=visible.copy()
        common[:,~np.isfinite(visible).all(0)]=np.nan
        intersection=recover(a,b,common,prior,trained)
        forecasts['common_fixed']=intersection['fixed_complete']
        forecasts['common_smooth']=intersection['smooth1092']
        np.savez_compressed(folder/(plate+'.npz'),**forecasts)
        y=matrix[np.ix_(q,genes[512:])].astype(float)
        rows[plate]={k:score(y,p,labels[q,0]) for k,p in forecasts.items()}
        blocks.append((labels[q,1],cross_losses(np.stack(list(forecasts.values())),y)))
        print(plate,flush=True,file=sys.stderr)
    summary=stress(list(forecasts),'smooth1092',blocks)
    def means(plates):
        return {k:aggregate([rows[i][k] for i in plates]) for k in forecasts}
    print(json.dumps(dict(summary=summary,mean=means(rows),other=means(set(rows)-{'7','8'}),
                          per_plate=rows),indent=2,allow_nan=False))


def infer(model,record):
    with np.load(model,allow_pickle=False) as f:
        names=f['visible'].tolist()
        if not record or not set(record)<=set(names):
            raise ValueError('Use a nonempty subset of the listed gene symbols')
        if not all(isinstance(v,(int,float)) and np.isfinite(v) for v in record.values()):
            raise ValueError('Require finite log2 changes')
        q=np.array([[record.get(k,np.nan) for k in names]],dtype=float)
        trained=(f['coeff'],f['size'],float(f['scale']))
        output=recover(f['a'],f['b'],q,{'complete':f['basis']},trained)
        return dict(zip(f['hidden'].tolist(),output['fixed_complete'][0].tolist()))


def export(root):
    labels,matrix,names,fit=context(root)
    hashes=np.array([int(hashlib.sha256(g.encode()).hexdigest()[:14],16) for g in names])
    genes=choose(np.isfinite(matrix).sum(0),hashes)
    a,b,prior=fit(np.arange(len(labels)),genes)
    coeff,size,scale=kernel_fit(a,b)
    path=root/'masked_rna_1092.npz'
    np.savez_compressed(path,visible=names[genes[:512]],hidden=names[genes[512:]],
                        a=a,b=b,basis=prior['complete'],coeff=coeff,size=size,scale=scale)
    probe=np.random.default_rng(1092).normal(size=(1,512))
    for n in [512,257]:
        probe[:,n:]=np.nan
        query=dict(reversed(list(zip(names[genes[:n]],probe[0,:n]))))
        expected=recover(a,b,probe,prior)['fixed_complete']
        np.testing.assert_allclose(list(infer(path,query).values()),expected[0],rtol=0.,atol=1.e-10)
    print(json.dumps(dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size,
                          trained=len(a),visible=names[genes[:512]].tolist(),hidden=names[genes[512:]].tolist()),indent=2))


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='predict':
        print(json.dumps(infer(Path(sys.argv[2]),json.loads(Path(sys.argv[3]).read_text())),allow_nan=False))
    else:
        {'score':run,'export':export}[mode](Path(sys.argv[2]))
