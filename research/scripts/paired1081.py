"""Cross-program prediction of simultaneous protein rank from RNA alone."""
import hashlib
import json
from pathlib import Path
import sys
import h5py
import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from scripts.acquire1079 import validate

PAIRS={'FrangiehIzar2021':'CD274','PapalexiSatija2021_eccite':'PDL1',
       'PapalexiSatija2021_eccite_arrayed':'PDL1'}


def ranks(x):
    return ((rankdata(x,axis=0)-.5)/len(x)).astype('float32')


def check_pair(left,right):
    if len(left)!=len(np.unique(left)) or not np.array_equal(left,right):
        raise ValueError('Non-unique or misaligned identifiers')


def index(group):
    return group[group.attrs['_index']][:].astype(str)


def column(obs,k):
    obj=obs[k]
    if isinstance(obj,h5py.Group):
        return np.append(obj['categories'][:],[b''])[obj['codes'][:]]
    return obj[:]


def matrix(source,names):
    x=source['X']
    if x.attrs['encoding-type']!='csc_matrix':
        raise ValueError('Expected CSC')
    width=int(x.attrs['shape'][0])
    cols={v:i for i,v in enumerate(index(source['var']))}
    pointers=x['indptr'][:]
    values=np.zeros((width,len(names)),dtype='float32')
    for j,key in enumerate(names):
        k=cols[key]
        sub=slice(pointers[k],pointers[k+1])
        values[x['indices'][sub],j]=x['data'][sub]
    return values


def encode(folder,experiment,genes):
    paths=[folder/f'{experiment}_{suffix}.h5ad' for suffix in ['RNA','protein']]
    for path in paths:
        entry=json.loads(path.with_suffix('.h5ad.json').read_text())
        if validate(path,entry['size'],entry['upstream_checksum'])!=entry['sha256']:
            raise ValueError('Changed assay')
    with h5py.File(paths[0]) as rna,h5py.File(paths[1]) as antibody:
        check_pair(index(rna['obs']),index(antibody['obs']))
        for k in ['perturbation','guide_id','perturbation_2','hto']:
            if k in rna['obs'] or k in antibody['obs']:
                np.testing.assert_array_equal(column(rna['obs'],k),column(antibody['obs'],k))
        depth=column(rna['obs'],'ncounts').astype('float32')
        if depth.min()<=0:
            raise ValueError('Empty RNA observation')
        x=np.empty((len(depth),len(genes)+1),dtype='float32')
        x[:,0]=ranks(depth)
        for start in range(0,len(genes),16):
            raw=matrix(rna,genes[start:start+16])
            x[:,1+start:1+start+raw.shape[1]]=ranks(raw/depth[:,None])
        return x,ranks(matrix(antibody,[PAIRS[experiment]])[:,0])


def fit(x,y,q):
    # Regress both the wide features and target on the two reference features first.
    trend=Ridge(alpha=1).fit(x[:,:2],y)
    base=trend.predict(q[:,:2])
    projection=Ridge(alpha=1).fit(x[:,:2],x[:,2:])
    residual=x[:,2:]-projection.predict(x[:,:2])
    coeff=Ridge(alpha=len(x)*.025).fit(residual,y-trend.predict(x[:,:2]))
    # Avoid a dense copy of the large receiving matrix.
    delta=q[:,2:]@coeff.coef_+coeff.intercept_-(
        q[:,:2]@(projection.coef_.T@coeff.coef_)+projection.intercept_@coeff.coef_)
    forest=ExtraTreesRegressor(n_estimators=48,min_samples_leaf=40,max_features=.4,
                               random_state=1081,n_jobs=1).fit(x[:,:65],y)
    pred=dict(constant=np.full(len(q),.5),depth=Ridge().fit(x[:,0:1],y).predict(q[:,0:1]),
              cognate=Ridge().fit(x[:,1:2],y).predict(q[:,1:2]),two=base,trees=forest.predict(q[:,:65]),
              ridge=Ridge(alpha=len(x)*.025).fit(x,y).predict(q),full=base+delta,
              rotated=Ridge(alpha=len(x)*.025).fit(x,np.roll(y,len(y)//2)).predict(q),
              distilled1081=base+.5*delta)
    return {key:v.clip(0,1) for key,v in pred.items()}


def run(root):
    folder=root/'acquisition'
    cache=root/'paired'
    cache.mkdir(exist_ok=True)
    symbols=[]
    for group in PAIRS:
        with h5py.File(folder/(group+'_RNA.h5ad')) as f:
            symbols.append(set(index(f['var'])))
    common=set.intersection(*symbols)
    genes=['CD274']+sorted(common-{'CD274'},key=lambda k:hashlib.sha256(k.encode()).digest())[:512]
    report={'common':len(common),'columns':len(genes)+1,'experiments':{}}
    (cache/'genes.json').write_text(json.dumps(genes))
    samples={}
    for group in PAIRS:
        x,y=encode(folder,group,genes)
        np.save(cache/(group+'.npy'),x)
        np.save(cache/(group+'_rank.npy'),y)
        ids=np.random.default_rng(1081).choice(len(y),min(len(y),32768),replace=False)
        samples[group]=x[ids],y[ids]
        print('encoded',group,len(y),file=sys.stderr,flush=True)
        del x,y
    for target in PAIRS:
        training=[g for g in PAIRS if g[:8]!=target[:8]]
        x,y=[np.concatenate(v) for v in zip(*(samples[g] for g in training))]
        q=np.load(cache/(target+'.npy'),mmap_mode='r')
        predictions=fit(x,y,q)
        np.savez_compressed(cache/(target+'_pred.npz'),**predictions)
        reference=np.load(cache/(target+'_rank.npy'))
        scores={name:float(np.mean((v.astype(float)-reference)**2)) for name,v in predictions.items()}
        report['experiments'][target]=dict(training=training,train_size=len(y),n=len(q),errors=scores)
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    run(Path(sys.argv[1]))
