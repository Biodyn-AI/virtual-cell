"""Issue matched 721 tree controls without reading a 719 forecast or score."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from scripts import systems_rna_filter_issue as source


PLAN = '901fc1a64b3884820567273f79a68f51d751489a436db841588c9dd07d5a55f7'
LOCK = '6f972f8547e27a1465d887eda6b0c80d2190b3c3fe4ada800ce6b00d89b104b6'
CODE = ('scripts/systems_rna_trees_issue.py','tests/test_systems_rna_trees_issue.py')
METHODS = ('boost','residual','forest')
NAMES = tuple(f'{axis}_{method}{tail}' for axis in ('wide','strict')
              for tail in ('','_tail') for method in METHODS)


def frozen_source():
    return {k:source.digest(source.REPO/k) for k in source.CODE}


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def training(y,hold):
    """Match 719 training labels without checking availability on held chromosomes."""
    if (hold.dtype!=bool or hold.shape!=(len(y),) or not hold.any() or y.shape!=(len(y),6)):
        raise ValueError('Incorrect held partition')
    eligible = np.flatnonzero(~hold)
    ids = eligible[np.isfinite(y[eligible]).all(axis=1)]
    if not len(ids):
        raise ValueError('No eligible observations')
    return ids,(y[ids]-np.median(y[ids],axis=0)).astype(np.float32)


def forest_sample(n,seed):
    if n<=4096:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n,4096,replace=False))


def model(method,seed):
    if method=='forest':
        return ExtraTreesRegressor(n_estimators=48,max_features=.5,max_depth=14,min_samples_leaf=24,
                                   bootstrap=False,n_jobs=1,random_state=seed)
    if method not in ('boost','residual'):
        raise ValueError('Unknown model')
    return HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.07,max_iter=80,
        max_leaf_nodes=15,min_samples_leaf=64,l2_regularization=1.,max_bins=63,
        early_stopping=False,random_state=seed)


def fit(inputs,ids,target,hold,seed):
    features,experts,available = inputs
    if (hold[ids].any() or target.shape!=(len(ids),6) or not np.isfinite(target).all()
            or features.shape[:3]!=(len(hold),6,2) or experts.shape!=available.shape
            or available.dtype!=bool or not available.any(-1).all()):
        raise ValueError('Invalid supervision or feature geometry')
    # Unavailable experts are zero in 719. Count zero as a valid expert where marked.
    mean = experts.sum(axis=-1,dtype=float)/available.sum(axis=-1)
    query = features[hold,:,0].reshape(-1,features.shape[-1])
    output = {}
    for method in METHODS:
        source.resources()
        pick = forest_sample(len(ids),seed) if method=='forest' else np.arange(len(ids))
        train = ids[pick]
        matrix = features[train].reshape(-1,features.shape[-1])
        weight = np.tile([2/3,1/3],len(train)*6)
        response = np.repeat(target[pick].ravel(),2)
        if method=='residual':
            response = response-mean[train].ravel()
        estimator = model(method,seed)
        estimator.fit(matrix,response,sample_weight=weight)
        value = estimator.predict(query).reshape(-1,6)
        if method=='residual':
            value += mean[hold,:,0]
        if not np.isfinite(value).all():
            raise ArithmeticError('Nonfinite predictions')
        output[method] = value
        del estimator,matrix
    return output


def crossfit(inputs,y,groups,split):
    if (groups.shape!=(len(y),) or not np.array_equal(np.unique(groups),np.arange(4))
            or split not in (0,1,2)):
        raise ValueError('Unexpected group or harvest')
    output = {k:np.full(y.shape,np.nan) for k in METHODS}
    checks = []
    for group in range(4):
        hold = groups==group
        seed = 72100+10*split+group
        ids,target = training(y,hold)
        # Reconstruct the 719 label mask explicitly and verify the centering.
        sentinel = y.copy()
        sentinel[hold] = np.nan
        old = np.flatnonzero(~hold & np.isfinite(sentinel).all(1))
        np.testing.assert_array_equal(ids,old)
        np.testing.assert_array_equal(target,(sentinel[old]-np.median(sentinel[old],axis=0)).astype('f'))
        selected = ids[forest_sample(len(ids),seed)]
        pred = fit(inputs,ids,target,hold,seed)
        for key,z in pred.items():
            output[key][hold] = z
        checks.append(dict(group=group,seed=seed,eligible=len(ids),held=int(hold.sum()),
                           forest=len(selected),training_rows=fingerprint(ids),
                           forest_rows=fingerprint(selected),held_rows=fingerprint(np.flatnonzero(hold))))
        print('Harvest',split,'chromosome group',group,'complete',flush=True)
    if not all(np.isfinite(v).all() for v in output.values()):
        raise ValueError('Missing held estimates')
    return output,checks


def validate_curves(anchors,ref,fixed,tail):
    """Independent interpolation in per-gene order on the specified clocks."""
    clock = np.array(source.CLOCKS)
    knots = np.r_[0,source.TIMES]
    mean = anchors.sum(axis=0)/3.
    expected = np.array([np.interp(clock,knots,np.r_[0,row]) for row in mean]).T
    np.testing.assert_allclose(fixed,expected,rtol=0.,atol=1.e-12)
    end = list(clock).index(480)
    expected[end+1:] += ref[end+1:]-ref[end]
    np.testing.assert_allclose(tail,expected,rtol=0.,atol=1.e-12)


def curves(anchors,ref):
    clock = np.array(source.CLOCKS)
    fixed = source.expand(anchors.mean(0),clock)
    tail = source.expand(anchors.mean(0),clock,ref)
    validate_curves(anchors,ref,fixed,tail)
    return fixed,tail


def run_map(root,key,genes,chromosome,bio):
    tag,pin = source.SOURCE[key]
    folder = source.study(root,tag)/'issued'
    path = source.inventory(folder,pin,['harvests.npz'])['harvests.npz']
    groups = source.folds(chromosome)
    bank = {k:np.empty((3,len(genes),6)) for k in METHODS}
    records = []
    with np.load(path) as packet:
        source.check_packet(packet,genes,chromosome)
        for split in range(3):
            source.resources()
            x,y = source.sample(packet,split)
            inputs = source.design(x,*bio,'filter')
            if not all(np.isfinite(v).all() for v in inputs):
                raise ValueError('Nonfinite design')
            estimates,checks = crossfit(inputs,y,groups,split)
            records.append(dict(harvest=split,features=[fingerprint(v) for v in inputs],groups=checks))
            for name in METHODS:
                bank[name][split] = estimates[name]
            del inputs,estimates
    return bank,records


def issue(dest):
    root,folder = dest.parent,dest/'issued'
    parent = source.study(root,'rna-filter')
    lock = parent/'frozen.sha256'
    paths = source.source_paths(root)
    outputs = [folder/k for k in ('forecasts.npz','anchors.npz','issued.json')]
    scripts = [source.REPO/k for k in (*source.CODE,*CODE)]
    sys.addaudithook(source.guard([*paths,*outputs,*scripts,lock,dest/'plan.md']))
    if source.digest(dest/'plan.md')!=PLAN or source.digest(lock)!=LOCK:
        raise ValueError('Unexpected study registration')
    registered = {name:pin for pin,name in (r.split() for r in lock.read_text().splitlines())}
    hashes = frozen_source()
    if any(registered[Path(k).name]!=v for k,v in hashes.items()) or registered['plan.md']!=source.PLAN:
        raise ValueError('Parent design changed')
    code = {**hashes,**{k:source.digest(source.REPO/k) for k in CODE}}
    source.resources()
    report = dict(study=721,plan=PLAN,parent=LOCK,code=code,names=NAMES,
                  numpy=np.__version__,sklearn=sklearn.__version__,
                  inputs={str(p.relative_to(root)):source.digest(p) for p in paths},maps={})
    genes,chromosome,bio,ref = source.biology(root)
    held,bank = {},{}
    for axis in ('wide','strict'):
        print('Begin',axis,flush=True)
        predictions,report['maps'][axis] = run_map(root,axis,genes,chromosome,bio)
        for method,value in predictions.items():
            name = axis+'_'+method
            held[name] = value
            bank[name],bank[name+'_tail'] = curves(value,ref)
    rna = np.stack([bank[k] for k in NAMES])
    if (rna.shape!=(12,16,19301) or not np.isfinite(rna).all() or rna[:,0].any()
            or len(set(NAMES))!=12 or any(source.digest(source.REPO/k)!=v for k,v in code.items())):
        raise ValueError('Invalid forecast, roster or code')
    source.resources()
    folder.mkdir()
    forecasts = dict(genes=genes,minutes=np.array(source.CLOCKS),names=np.array(NAMES),rna=rna)
    anchors = dict(genes=genes,chromosome=chromosome,minutes=source.TIMES,
                   names=np.array(list(held)),predictions=np.stack(list(held.values())))
    for path,fields in zip(outputs[:2],[forecasts,anchors],strict=True):
        with path.open('xb') as f:
            np.savez_compressed(f,**fields)
        with np.load(path) as packet:
            for k,v in fields.items():
                np.testing.assert_array_equal(packet[k],v)
    report['files'] = {p.name:source.digest(p) for p in outputs[:2]}
    with outputs[-1].open('x') as out:
        json.dump(report,out,allow_nan=False,indent=2)
        out.write('\n')
    print('Issued',source.digest(outputs[-1]),flush=True)


if __name__=='__main__':
    source.torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        issue(Path(sys.argv[1]).resolve())
