"""Preserve original same-receiver TabDPT tensor controls for signed protein changes."""
import fcntl
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
import numpy as np
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def pack_controls(triples,rows):
    if len(triples)!=8:raise ValueError('Eight registered native ensemble calls required')
    contexts={};logits={}
    for i,(x,y,raw) in enumerate(triples):
        if (x.ndim!=3 or y.ndim!=2 or x.shape[0]!=1 or y.shape!=(1,x.shape[1]-rows)
                or raw.shape!=(rows,1,2064) or raw.dtype!=np.float32 or not np.isfinite(raw).all()):
            raise ValueError('Wrong original tensor coverage')
        key=f'case_{i:02d}';contexts[key+'_x']=x;contexts[key+'_y']=y;logits[key]=raw
    return contexts,logits


def reference(stage,label):
    import torch
    from tabdpt.model import TabDPTModel
    from tabdpt.regressor import TabDPTRegressor
    from repeat_turnover_change_sources import STUDIES
    import repeat_turnover_sparse_predict as original
    packet=stage/(label+'_packet.npz')
    meta=json.loads(packet.with_suffix('.json').read_text())
    root=stage.parent.parents[1]/STUDIES[meta['family']]
    if (digest(packet)!=meta['packet'] or meta['held_protein_outcomes'] or
            digest(Path(original.__file__))!=digest(root/'repro/repeat_turnover_sparse_predict.py')):
        raise ValueError('Original receiving recipe or packet changed')
    weights=stage.parent/'public_cache/tabdpt1_3.safetensors'
    if digest(weights)!='97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb':raise ValueError(weights)
    with np.load(packet) as b:x,y,q,ids=(b[k] for k in ('x','y','q','ids'))
    out=stage/'reference_tabdpt'/label;out.mkdir(parents=True,exist_ok=True)
    full=meta['site']!='dundee';rows=min(256,len(q));triples=[];calls=0
    pre=TabDPTRegressor._preprocess;forward=TabDPTModel.forward
    # The full registered query matrix goes through the untouched preprocessor. Only
    # its outer query loop is shortened for the two large receiving cohorts.
    def first_chunk(model,features,**kwargs):
        prepared=pre(model,features,**kwargs)
        if len(model.X_test)!=len(q):raise ValueError('Missing preprocessed receivers')
        if not full:model.X_test=model.X_test[:rows]
        return prepared
    with open('/tmp/vcell-balanced-erk-reference.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        def record(model,*,x_src,y_src,is_cls):
            nonlocal calls
            if is_cls:raise ValueError('Unexpected classification')
            out=forward(model,x_src=x_src,y_src=y_src,is_cls=False)
            if calls%(int(np.ceil(len(q)/256)) if full else 1)==0:
                triples.append(tuple(a.detach().cpu().contiguous().numpy().copy() for a in (x_src,y_src,out)))
            if calls==0:
                repeat=forward(model,x_src=x_src,y_src=y_src,is_cls=False)
                torch.testing.assert_close(out,repeat,rtol=0,atol=0)
            calls+=1
            fcntl.flock(lock,fcntl.LOCK_UN);time.sleep(.03);fcntl.flock(lock,fcntl.LOCK_EX)
            return out
        with patch.object(TabDPTRegressor,'_preprocess',first_chunk),patch.object(TabDPTModel,'forward',record):
            output=original.public(x,y,q,'tabdpt',weights)
    contexts,raw=pack_controls(triples,rows)
    n=len(q) if full else rows;names=sorted(output)
    if names!=['mean','median'] or any(output[name].shape!=(n,) or not np.isfinite(output[name]).all() for name in names):
        raise ValueError('Incomplete original protein-scale summary')
    files={'contexts.npz':contexts,'cpu_logits.npz':raw,'cpu_summaries.npz':dict(
        ids=ids[:n],names=np.array(names),values=np.column_stack([output[k] for k in names]))}
    for path,columns in files.items():save_npz(out/path,columns)
    save_json(out/'verified.json',dict(files={p:digest(out/p) for p in files},packet=digest(packet),source=digest(Path(original.__file__)),
              model=digest(weights),implementation=digest(Path(__file__)),rows=len(q),shape=list(x.shape),reference_queries=rows,
              reference_summaries=n,entire_physical_bank=full,first_chunk_native_repeat=True,held_protein_outcomes=0))


if __name__=='__main__':reference(Path(sys.argv[1]).resolve(),sys.argv[2])
