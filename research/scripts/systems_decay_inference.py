"""Study 740. Run isolated chromosome prediction workers and join after issuance."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts.systems_promoters_issue import digest, guard, inventory, REPO, resources
from scripts.systems_polymerase_controls import folds
from vhcell import systems_decay_inference as model

PLAN = '157e3f6d2afb35f985be90a4cfc117d5bf945f424de7adb18f1a27ec908b14cd'
SOURCE = {'architecture':'1e921e3f69e4e3dd9ffb27e7ba87add21f6e9d7a7341002b75b78caba486350b',
          'decay-atlas':'068df1ac64bfaee4541b4a74ed8636a0c8914c741b84d0dd6beb327ede4a25cd',
          'decay-folds':'15944e1e618fac6425ea51bb2750751eb966e7ffb337fa6c79f0cddd02908106'}
CODE = ('src/vhcell/systems_decay_inference.py','scripts/systems_decay_inference.py',
        'tests/test_systems_decay_inference.py','tests/test_systems_decay_inference_issue.py',
        'scripts/systems_polymerase_controls.py','scripts/systems_promoters_issue.py')
NAMES = model.NEURAL+model.CONTROLS


def validate(mask,y,chrom):
    if (mask.dtype!=bool or mask.shape!=chrom.shape or y.shape!=(len(mask),4)
            or not mask.any() or mask.all() or np.isfinite(y[mask]).any() or np.isinf(y).any()
            or set(chrom[mask])&set(chrom[~mask])):
        raise ValueError('Leaking chromosome or label')


def combine(n,parts,k):
    all_y = np.empty((k,n,4))
    weights = np.empty((n,4,3))
    covered = np.zeros(n,int)
    if len(parts)!=4:
        raise ValueError('Wrong number of folds')
    for ids,y,w in parts:
        if ((ids<0).any() or (ids>=n).any() or len(ids)==0 or y.shape!=(k,len(ids),4)
                or w.shape!=(len(ids),4,3) or np.any(w<0) or not np.isfinite(y).all()
                or not np.isfinite(w).all() or not (np.exp2(y)>0.).all() or not np.isfinite(np.exp2(y)).all()):
            raise ValueError('Invalid predictions')
        np.testing.assert_allclose(w.sum(2),1.,atol=1.e-6)
        np.add.at(covered,ids,1)
        all_y[:,ids],weights[ids] = y,w
    if np.any(covered!=1):
        raise ValueError('Duplicated or missing gene')
    return all_y,weights


def stamp():
    return {k:digest(REPO/k) for k in CODE}


def write(path,doc):
    with path.open('x') as out:
        json.dump(doc,out,indent=2,allow_nan=False)
        out.write('\n')
    print(path.name,digest(path),flush=True)


def worker(dest,fold):
    if fold not in range(4):
        raise ValueError('Not a training fold')
    targets = ['architecture.npz','context.npz',f'train{fold}.npz']
    roots = [dest.parent/('2026-12-18-systems-'+k)/'issued' for k in SOURCE]
    folder = dest/f'fold{fold}'
    packet,receipt = folder/'predictions.npz',folder/'issued.json'
    sys.addaudithook(guard([dest/'plan.md',dest/'program.json',packet,receipt,
        *(d/'issued.json' for d in roots),*(d/f for d,f in zip(roots,targets,strict=True))]))
    code = stamp()
    if digest(dest/'plan.md')!=PLAN or json.loads((dest/'program.json').read_bytes())!=code:
        raise ValueError('Program changed')
    resources()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    paths = [inventory(d,pin,[f])[f] for d,pin,f in zip(roots,SOURCE.values(),targets,strict=True)]
    with np.load(paths[0]) as a,np.load(paths[1]) as b,np.load(paths[2]) as t:
        genes,chrom,programs = t['genes'],t['chromosome'],t['programs']
        for z in a,b:
            np.testing.assert_equal(z['genes'],genes)
        valid = a['valid']
        np.testing.assert_equal(valid,b['valid'])
        np.testing.assert_equal(folds(chrom),t['fold'])
        hold,y = t['fold']==fold,t['log2_min']
        validate(hold,y,chrom)
        x = model.design(a['features'],b['features'],b['codons'],b['pairs'],~hold)
    point = {}
    start = time.monotonic()
    for name in model.NEURAL:
        resources()
        point[name],w = model.regional(x,hold,y,name)
        if name=='routes':
            weights = w
        print(fold,name,round(time.monotonic()-start,1),flush=True)
    resources()
    point.update(model.conventional(x,hold,y))
    pred = np.stack([point[k] for k in NAMES])
    if not np.isfinite(pred).all() or list(point)!=list(NAMES) or stamp()!=code:
        raise ValueError('Forecast roster or code changed')
    folder.mkdir()
    with packet.open('xb') as f:
        np.savez_compressed(f,ids=np.flatnonzero(hold),genes=genes[hold],chromosome=chrom[hold],
            programs=programs,valid=valid[hold],log2_min=pred,weights=weights,names=NAMES)
    write(receipt,dict(fold=fold,code=code,study=740,plan=PLAN,source=SOURCE,genes=int(hold.sum()),
          names=NAMES,torch=torch.__version__,numpy=np.__version__,files={packet.name:digest(packet)}))


def join(dest,pins):
    """The join may read forecasts and their receipts only."""
    folders = [dest/f'fold{k}' for k in range(4)]
    out = dest/'issued'
    packet,receipt = out/'predictions.npz',out/'issued.json'
    sys.addaudithook(guard([packet,receipt,dest/'plan.md',dest/'program.json',
             *(d/k for d in folders for k in ('issued.json','predictions.npz'))]))
    code = stamp()
    if digest(dest/'plan.md')!=PLAN or json.loads((dest/'program.json').read_bytes())!=code:
        raise ValueError('Changed issuer')
    genes,chrom = np.full(19301,'',dtype='U128'),np.full(19301,'',dtype='U32')
    valid = np.zeros(len(genes),bool)
    parts = []
    for k,(folder,pin) in enumerate(zip(folders,pins,strict=True)):
        file = inventory(folder,pin,['predictions.npz'])['predictions.npz']
        note = json.loads((folder/'issued.json').read_bytes())
        if note['code']!=code or note['fold']!=k or note['source']!=SOURCE or note['plan']!=PLAN:
            raise ValueError('Mismatched fold')
        with np.load(file) as data:
            np.testing.assert_equal(data['names'],list(NAMES))
            if k==0:
                programs = data['programs']
            else:
                np.testing.assert_equal(data['programs'],programs)
            ids = data['ids']
            genes[ids],chrom[ids],valid[ids] = data['genes'],data['chromosome'],data['valid']
            np.testing.assert_equal(genes[ids],data['genes'])
            np.testing.assert_equal(chrom[ids],data['chromosome'])
            np.testing.assert_equal(folds(chrom[ids]),k)
            parts.append((ids,data['log2_min'],data['weights']))
    pred,weights = combine(len(genes),parts,len(NAMES))
    if len(set(genes))!=19301 or valid.sum()!=18967:
        raise ValueError('Different universe')
    out.mkdir()
    with packet.open('xb') as f:
        np.savez_compressed(f,genes=genes,chromosome=chrom,fold=folds(chrom),valid=valid,
                            programs=programs,log2_min=pred,weights=weights,names=NAMES)
    write(receipt,dict(study=740,plan=PLAN,source=SOURCE,code=code,folds=pins,nominee='routes',
        names=NAMES,programs=programs.tolist(),shape=pred.shape,files={packet.name:digest(packet)}))


if __name__=='__main__':
    dest = Path(sys.argv[1]).resolve()
    if sys.argv[2]=='join':
        join(dest,sys.argv[3:])
    else:
        worker(dest,int(sys.argv[2]))
