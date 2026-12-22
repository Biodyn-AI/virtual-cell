"""Harvest every genuine, pre-network TabDPT input hash before GPU production."""
import json
from pathlib import Path
import sys

import numpy as np

from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz
from repeat_turnover_gpu_tabdpt import WEIGHTS


def collect(folder,checkpoint):
    import torch
    from tabdpt.regressor import TabDPTRegressor
    from repeat_turnover_transfer37_tabdpt_original import tensor_hash

    if digest(checkpoint)!=WEIGHTS:raise ValueError('Different genuine TabDPT parameters')
    torch.set_num_threads(1)
    model=TabDPTRegressor(model_weight_path=str(checkpoint),device='cpu',use_flash=False,compile=False,verbose=False)
    stage=folder/'originals';out=folder/'runpod_gpu_tabdpt/native_inputs';out.mkdir(exist_ok=True)
    values=json.loads((stage/'source_packets.json').read_text())['cases'];receipts={}
    for case,signature in sorted(values.items()):
        file=stage/(case+'_packet.npz')
        if digest(file)!=signature:raise ValueError('Different prospective design')
        with np.load(file) as b:x,y,q=(b[k] for k in ('x','y','q'))
        if x.shape[1]>model.max_features or len(y)>1536:raise ValueError('Needs fresh projected/retrieved context validation')
        nx=x.shape[1];model.fit(x,y);calls=[];perms=[];compact=None;relative=case+'.npz'
        for seed in model._get_ensemble_iterator(8,42):
            batch=model._preprocess(q,context_size=len(y),seed=int(seed),normalize_y_ctx=True)
            perm=batch.feat_perm.cpu();inv=torch.argsort(perm)
            if compact is None:
                # All registered designs fit below the 128 published feature
                # columns. The eight seeds permute the same unpadded features.
                compact={k:v[0,:,:nx].index_select(-1,inv).contiguous() for k,v in
                         [('x',batch.X_ctx),('q',batch.X_query)]}
                compact.update(y=batch.y_ctx,mean=batch.mean_y,sd=batch.std_y)
            for key,actual in [('x',batch.X_ctx),('q',batch.X_query)]:
                torch.testing.assert_close(compact[key].index_select(-1,perm),actual[0,:,:nx],rtol=0,atol=0)
                if torch.count_nonzero(actual[0,:,nx:]):raise ValueError('Unexpected source padding')
            torch.testing.assert_close(batch.y_ctx,compact['y'],rtol=0,atol=0)
            perms.append(perm.numpy())
            for start in range(0,len(q),256):
                queries=batch.X_query[:,start:start+256]
                calls.append(dict(x=tensor_hash(torch.cat([batch.X_ctx,queries],dim=1)),
                                  y=tensor_hash(batch.y_ctx),rows=queries.shape[1]))
        archive=out/relative
        save_npz(archive,dict(**{k:v.numpy() for k,v in compact.items()},permutations=np.stack(perms)))
        native=stage/'public'/(case+'_tabdpt.json')
        original=None
        if native.exists():
            saved=json.loads(native.read_text())
            raw=[{k:r[k] for k in ('x','y','rows')} for r in saved['raw_forwards']]
            if saved['packet']!=signature or raw!=calls:raise ValueError(f'Native CPU forward receipts differ at {case}')
            original=digest(native)
        receipts[case]=dict(packet=signature,compact=digest(archive),genuine_complete=original,calls=calls)
        print(case,len(calls),original,flush=True)
    if not all(receipts[k+'_covered_direct']['genuine_complete'] for k in ('cambridge','nagoya')):
        raise ValueError('Both physical control sites are required')
    save_json(out/'source.json',dict(cases=receipts,weights=WEIGHTS,implementation=digest(Path(__file__)),
              torch=torch.__version__,held_protein_outcomes=0))


if __name__=='__main__':collect(Path(sys.argv[1]),Path(sys.argv[2]))
