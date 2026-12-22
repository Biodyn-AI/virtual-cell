"""Issue one independently reproducible native Kumo or TabICL protein-imputation bank."""
from hashlib import file_digest
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np


def checksum(path):
    with path.open('rb') as stream:return file_digest(stream,'sha256').hexdigest()


def issue(base,group,engine,attempt):
    import torch
    import repeat_kumo_regression as kumo
    import repeat_tabicl_regression as tabicl
    root=base/'f122';p=root/'packets'/(group+'.npz')
    proof=json.loads(p.with_suffix('.json').read_text())
    if proof['packet']!=checksum(p) or proof['held_values_decoded'] or engine not in proof['engines']:
        raise ValueError('Different frozen receiving packet')
    with np.load(p) as z:
        x,y,q,ids,train=(z[k] for k in ('x','y','q','ids','train_ids'))
    if len(train)!=32 or len(set(train)&set(ids)) or x.shape!=(32,2) or q.shape!=(len(ids),2):
        raise ValueError('Misaligned or non-disjoint receiving cells')
    threads=1 if attempt.endswith('_single') else 2
    torch.set_num_threads(threads)
    cube=[]
    if engine=='kumo_medium':
        path=base/'cache/hub';weight=kumo.CHECKPOINTS['medium'];native=kumo.summarize_quantiles
        def capture(raw):
            output=native(raw);cube.append(raw.copy());return output
        with patch.object(kumo,'summarize_quantiles',capture):
            forecasts=kumo.kumo_predict(x,y,q,path,'medium','cpu',8,256)
        wrapper=Path(kumo.__file__)
    elif engine=='tabicl':
        path=root/'tabicl-regressor-v2-20260212.ckpt';weight=checksum(path)
        if weight!='0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a':
            raise ValueError('Different original TabICLv2 checkpoint')
        forecasts=tabicl.tabicl_predict(x,y,q,str(path),'cpu',8,query_batch_size=192)
        wrapper=Path(tabicl.__file__)
    else:raise ValueError('Unknown protein comparator')
    names=sorted(forecasts)
    estimates=np.column_stack([forecasts[n] for n in names])
    if estimates.shape!=(len(ids),2) or not np.isfinite(estimates).all():raise ValueError('Invalid native protein forecast')
    bank=dict(ids=ids,train_ids=train,names=np.array([engine+'/'+n for n in names]),values=estimates)
    if cube:
        bank['quantiles']=np.concatenate(cube)
        if bank['quantiles'].shape!=(len(ids),999):raise ValueError('Incomplete original Kumo grid')
    out=root/attempt/(group+'_'+engine+'.npz');out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out,**bank)
    out.with_suffix('.json').write_text(json.dumps(dict(output=checksum(out),packet=checksum(p),wrapper=checksum(wrapper),weights=weight,
        rows=len(ids),held_values_decoded=0,estimators=8,seed=42,device='cpu',**({'threads':threads} if attempt.endswith('_single') else {})),indent=2)+'\n')


if __name__=='__main__':issue(Path(sys.argv[1]),*sys.argv[2:5])
