"""Issue each native 24-hour comparator from disjoint historical laboratories and genes."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def capture_quantiles(values,summarize,blocks):
    # NumPy's rowwise float32 mean has different reduction order on native
    # column-major pandas output. Keep the published layout through verification.
    native=summarize(values)
    copied=values.copy(order='K')
    np.testing.assert_array_equal(copied.mean(axis=1),native['quantile_average'])
    blocks.append(copied)
    return native


def run(folder,role,engine,attempt):
    import repeat_turnover_sparse_predict as science
    import repeat_kumo_regression as kumo
    from repeat_turnover_24h_native_conventional import conventional
    p=folder/'originals'/(role+'_packet.npz');source=json.loads((folder/'source.json').read_text());meta=json.loads(p.with_suffix('.json').read_text())
    if digest(p)!=source['cases'][role] or meta['held_protein_outcomes'] or meta['registration']!=source['plan']:
        raise ValueError('Different source-only comparison')
    with np.load(p) as b:ids,train,x,y,q=(b[n] for n in ('ids','train_ids','x','y','q'))
    if len(set(train))!=len(y) or len(ids)!=1024 or set(ids)&{g.split('|',1)[1] for g in train}:raise ValueError('Changed gene exclusion')
    area=folder/'runs'/role/engine/attempt;area.mkdir(parents=True,exist_ok=True);quant=[];forwards=[];observed={}
    prefix=Path('/workspace/vcell_shared');mode='cpu';checkpoint=None
    if engine=='conventional':
        output=conventional(x,y,q);observed['source']=digest(Path(sys.modules['repeat_turnover_24h_native_conventional'].__file__))
    else:
        with ExitStack() as stack:
            if engine.startswith('kumo_'):
                size=engine.split('_')[1];checkpoint=prefix/'hub';observed['weights']=kumo.CHECKPOINTS[size];observed['wrapper']=digest(Path(kumo.__file__))
                from repeat_turnover_cpu_spill import spilled_cpu_contexts
                stack.enter_context(spilled_cpu_contexts(area))
                original=kumo.summarize_quantiles
                def record(a):return capture_quantiles(a,original,quant)
                stack.enter_context(patch.object(kumo,'summarize_quantiles',record))
            elif engine=='tabicl':
                import repeat_tabicl_regression as tabicl
                checkpoint=prefix/'weights/tabicl-regressor-v2-20260212.ckpt';observed['wrapper']=digest(Path(tabicl.__file__));observed['weights']=digest(checkpoint)
                if observed['weights']!='0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a':raise ValueError('Different TabICL weights')
            elif engine=='tabdpt':
                from tabdpt.model import TabDPTModel
                checkpoint=prefix/'weights/tabdpt1_3.safetensors';observed['weights']=digest(checkpoint)
                if observed['weights']!='97dc3b60bfad6b42ec1a07b7e121d86b0fc7c9fd67c8d2eaac3d815da197eacb':raise ValueError('Different TabDPT weights')
                base=TabDPTModel.forward
                def record(model,*,x_src,y_src,is_cls):
                    out=base(model,x_src=x_src,y_src=y_src,is_cls=is_cls);a=out.detach().cpu().contiguous().numpy()
                    if a.shape[1:]!=(1,2064) or not np.isfinite(a).all():raise ValueError('Invalid native TabDPT regression head')
                    raw=area/f'raw_{len(forwards):03d}.npz';np.savez_compressed(raw,raw=a);forwards.append(digest(raw));return out
                stack.enter_context(patch.object(TabDPTModel,'forward',record))
            else:raise ValueError(engine)
            if engine=='tabicl' and attempt.endswith('_single'):
                import torch
                torch.set_num_threads(1)
                output=tabicl.tabicl_predict(x,y,q,str(checkpoint),'cpu',8,query_batch_size=192)
                observed['threads']=1
            else:
                output=science.public(x,y,q,engine,checkpoint)
    names=sorted(output);values=np.column_stack([output[n] for n in names]);extras={}
    if len(ids)!=len(values) or not np.isfinite(values).all():raise ValueError('Incomplete equal-input forecast')
    if quant:
        extras['quantiles']=np.concatenate(quant);np.testing.assert_equal(extras['quantiles'][:,499],output['median'])
        np.testing.assert_equal(extras['quantiles'].mean(1),output['quantile_average'])
    if engine=='tabdpt' and len(forwards)!=32:raise ValueError('Incomplete native eight-seed source')
    bank=area/'issued.npz';np.savez_compressed(bank,names=names,ids=ids,train_ids=train,values=values,**extras)
    note=dict(output=digest(bank),role=role,method=engine,packet=meta['packet'],source=source['plan'],rows=len(ids),
              n_train=len(train),device=mode,weights=observed,raw_logits=forwards,wrapper=digest(Path(science.__file__)),held_values_decoded=0)
    (area/'issued.json').write_text(json.dumps(note,indent=2)+'\n')


if __name__=='__main__':run(Path(sys.argv[1]),*sys.argv[2:])
