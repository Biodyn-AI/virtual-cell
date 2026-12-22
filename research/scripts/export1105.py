"""Refit the tested fixed estimator with the larger collection, keeping the 1092 panel."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts.scale1102 import inputs
from scripts.mask1092 import factors, kernel_fit, infer, recover
from scripts.transfer1096 import digest


def training_rows(panel, cut):
    keep = np.isfinite(panel).all(1)
    if not keep[:cut].all() or not keep[cut:].any():
        raise ValueError('Require all original rows and additional complete cases')
    return np.flatnonzero(keep)


def export(root):
    parent = root/'masked_rna_1092.npz'
    archive = json.loads(Path('results/mask1092_checkpoint.json').read_text())
    issued = json.loads(Path('results/scale1102_issued.json').read_text())
    if digest(parent)!=archive['sha256']:
        raise ValueError('Unrecognized original checkpoint')
    rows,panels,cut,covariance,receipts = inputs(root)
    if issued['files']!=receipts or cut!=archive['trained']:
        raise ValueError('Unexpected training roster')
    import pyarrow.parquet as pq
    symbols = pq.read_table(root/'acquisition/gene_metadata.parquet',columns=['gene_symbol']).column(0).to_pylist()
    lookup = {name:i for i,name in enumerate(symbols)}
    idx,external,atlas = covariance(np.array([lookup[k] for k in archive['visible']+archive['hidden']]))
    panel = panels[:,idx].astype(float)
    eligible = training_rows(panel,cut)
    train = panel[eligible]
    a,b = np.split(train,2,axis=1)
    with np.load(parent,allow_pickle=False) as f:
        np.testing.assert_equal(a[:cut],f['a'])
        np.testing.assert_equal(b[:cut],f['b'])
    basis = factors(train,external,atlas)['complete']
    coeff,size,scale = kernel_fit(a,b)
    path = root/'masked_rna_1105.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream,visible=np.array(archive['visible']),hidden=np.array(archive['hidden']),
                            a=a,b=b,basis=basis,coeff=coeff,size=size,scale=scale)
    probe = np.random.default_rng(1105).normal(size=(2,512))
    probe[1,::4] = np.nan
    pred = recover(a,b,probe,{'complete':basis},(coeff,size,scale))['fixed_complete']
    for row,target in zip(probe,pred,strict=True):
        record = {k:v for k,v in reversed(list(zip(archive['visible'],row))) if np.isfinite(v)}
        loaded = infer(path,record)
        np.testing.assert_allclose([loaded[k] for k in archive['hidden']],target,atol=1.e-10,rtol=0.)
    return dict(sha256=digest(path),bytes=path.stat().st_size,trained=len(a),original=cut,
                excluded=len(rows)-len(eligible),panel='results/mask1092_checkpoint.json',
                input_digest=digest(Path('results/scale1102_issued.json')))


if __name__=='__main__':
    print(json.dumps(export(Path(sys.argv[1])),indent=2))
