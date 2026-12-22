"""Study 742. Run isolated chromosome prediction workers and join after issuance."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts.systems_promoters_issue import digest, guard, inventory, REPO, resources
from scripts.systems_polymerase_controls import folds
from vhcell import systems_decay_latent as model
from vhcell.systems_decay_inference import design
from scripts.systems_decay_inference import SOURCE, CODE as ORIGINAL, validate, write

PLAN = '1983fc509ef20eec9cb10abbd1736099ad9c88dba67d5585c0f3e00ded0daadb'
CODE = (*ORIGINAL,'src/vhcell/systems_decay_latent.py','scripts/systems_decay_latent.py',
        'tests/test_systems_decay_latent.py','tests/test_systems_decay_latent_issue.py')
NAMES = model.NAMES


def combine(n,parts):
    if len(parts)!=4:
        raise ValueError('Missing folds')
    forecast = np.empty((len(NAMES),n,4))
    coverage = np.zeros(n,int)
    for ids,y in parts:
        if ((ids<0).any() or (ids>=n).any() or len(ids)==0 or y.shape!=(len(NAMES),len(ids),4)
                or not np.isfinite(y).all() or not (np.exp2(y)>0.).all() or not np.isfinite(np.exp2(y)).all()):
            raise ValueError('Unusable fold')
        np.add.at(coverage,ids,1)
        forecast[:,ids] = y
    if np.any(coverage!=1):
        raise ValueError('Missing or duplicated genes')
    return forecast


def stamp():
    return {k:digest(REPO/k) for k in CODE}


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
        x = design(a['features'],b['features'],b['codons'],b['pairs'],~hold)
    start = time.monotonic()
    def before():
        print('Training',fold,round(time.monotonic()-start,1),flush=True)
        resources()
    pred,stats = model.fit(x,hold,y,guard=before)
    if not np.isfinite(pred).all() or stamp()!=code:
        raise ValueError('Forecast roster or code changed')
    folder.mkdir()
    with packet.open('xb') as f:
        np.savez_compressed(f,ids=np.flatnonzero(hold),genes=genes[hold],chromosome=chrom[hold],
            programs=programs,valid=valid[hold],log2_min=pred,names=NAMES)
    write(receipt,dict(fold=fold,code=code,study=742,plan=PLAN,source=SOURCE,genes=int(hold.sum()),
          names=NAMES,statistics=stats,torch=torch.__version__,numpy=np.__version__,files={packet.name:digest(packet)}))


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
            parts.append((ids,data['log2_min']))
    pred = combine(len(genes),parts)
    if len(set(genes))!=19301 or valid.sum()!=18967:
        raise ValueError('Different universe')
    out.mkdir()
    with packet.open('xb') as f:
        np.savez_compressed(f,genes=genes,chromosome=chrom,fold=folds(chrom),valid=valid,
                            programs=programs,log2_min=pred,names=NAMES)
    write(receipt,dict(study=742,plan=PLAN,source=SOURCE,code=code,folds=pins,nominee='latent',
        names=NAMES,programs=programs.tolist(),shape=pred.shape,files={packet.name:digest(packet)}))


if __name__=='__main__':
    dest = Path(sys.argv[1]).resolve()
    if sys.argv[2]=='join':
        join(dest,sys.argv[3:])
    else:
        worker(dest,int(sys.argv[2]))
