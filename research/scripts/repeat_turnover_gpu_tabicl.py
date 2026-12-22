"""Verify the complete original TabICL mean and median on two protein laboratories."""
import ast
import json
import os
from pathlib import Path
import sys

import numpy as np
from repeat_turnover_gpu_original import FAMILY,digest

ADAPTER='9ea2cdab6a8697ad55b18ffa5f192831535dfaf8578275c9f990492c61018fd9'
WEIGHTS='0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a'


def compare(expected,actual):
    for key in ('ids','train_ids','names'):np.testing.assert_array_equal(expected[key],actual[key])
    np.testing.assert_array_equal(actual['names'],['tabicl/mean','tabicl/median'])
    if expected['values'].shape!=actual['values'].shape or actual['values'].shape!=(len(actual['ids']),2):
        raise ValueError('Different receiving rows or published summaries')
    delta=np.abs(expected['values'].astype(float)-actual['values'])
    maximum=delta.max(axis=0);mean=delta.mean(axis=0)
    if not np.isfinite(delta).all() or maximum.max()>1e-5 or mean.max()>2e-6:
        raise ValueError(f'Native protein units changed: maxima {maximum}, means {mean}')
    return dict(maximum=maximum.tolist(),mean=mean.tolist(),number=delta.size)


def issue(root,case,device,rows,attempt):
    deterministic=attempt.startswith('det_')
    if deterministic:os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    import torch
    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
    import repeat_tabicl_regression as sdk
    import repeat_turnover_sparse_predict as science
    stage=root/'analyses'/FAMILY/'originals';p=stage/(case+'_packet.npz');meta=json.loads(p.with_suffix('.json').read_text())
    source=stage.parent/'repro';weight=root/'f122/tabicl-regressor-v2-20260212.ckpt';registry=json.loads((stage/'source_packets.json').read_text())
    if (digest(p)!=meta['packet'] or registry['cases'][case]!=meta['packet'] or meta['held_protein_outcomes'] or 'tabicl' not in meta['engines'] or
        digest(weight)!=WEIGHTS or digest(Path(sdk.__file__))!=digest(source/'repeat_tabicl_regression.py') or
        digest(Path(science.__file__))!=digest(source/'repeat_turnover_sparse_predict.py')):raise ValueError('Different frozen model or source')
    with np.load(p) as z:x,y,q,ids,train=(z[k] for k in ('x','y','q','ids','train_ids'))
    if rows:
        if rows!=192:raise ValueError('Expected one complete frozen prediction batch')
        q,ids=q[:rows],ids[:rows]
    predict=science.public
    if device=='gpu':
        # The genuine F116/F68 TabICL call preserves all eight estimators and uses FP32.
        original=Path('/workspace/f116/run_cuda.py')
        if digest(original)!=ADAPTER:raise ValueError('Different GPU adapter')
        tree=ast.parse(original.read_bytes())
        tree.body=[node for node in tree.body if isinstance(node,(ast.Import,ast.ImportFrom)) or
                   isinstance(node,ast.FunctionDef) and node.name=='cuda_public']
        namespace={};exec(compile(tree,str(original),'exec'),namespace);predict=namespace['cuda_public']
        torch.cuda.set_per_process_memory_fraction(.84)
    elif device!='cpu':raise ValueError('Unknown device')
    preds=predict(x,y,q,'tabicl',weight);names=sorted(preds);values=np.column_stack([preds[n] for n in names])
    out=root/'gpu_tabicl'/attempt/(case+'_tabicl.npz');out.parent.mkdir(parents=True,exist_ok=True)
    bank=dict(ids=ids,train_ids=train,names=np.array(['tabicl/'+n for n in names]),values=values);compare(bank,bank)
    np.savez_compressed(out,**bank)
    side=dict(packet=meta['packet'],source=meta['registration'],output=digest(out),wrapper=digest(Path(science.__file__)),rows=len(q),
              sources={'weights':WEIGHTS},raw_forwards=[],queries=[len(q[i:i+192]) for i in range(0,len(q),192)],held_outcomes_read=0,
              device=device,deterministic=deterministic,adapter=ADAPTER if device=='gpu' else None,peak_gpu_bytes=torch.cuda.max_memory_reserved() if device=='gpu' else 0)
    out.with_suffix('.json').write_text(json.dumps(side,indent=2)+'\n')


if __name__=='__main__':issue(Path(sys.argv[1]),*sys.argv[2:4],int(sys.argv[4]),sys.argv[5])
