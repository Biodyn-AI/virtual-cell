"""Use independent recipient reference cells to downweight unreliable historical dynamics."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from superiority_time_replication import train,add_mixtures
from superiority_time_release import expected_curves,adapt


def calibration_weights(predictions,observations):
    med=np.nanmedian(observations,axis=0)
    scale=np.maximum(np.nanmedian(abs(observations-med),axis=0),1e-6)
    loss=np.nanmean(abs(predictions-observations),axis=1)/scale
    def softmax_loser(errors):
        z=-(errors-errors.min(axis=0))/.25
        e=np.exp(z)
        return e/e.sum(axis=0)
    return .5*(softmax_loser(loss)+softmax_loser(loss.mean(axis=1,keepdims=True)))


def receiver_bank(query,calibration,ref_y,base,shapes,weights):
    ordered=np.flatnonzero(calibration)
    if len(ordered)!=12:raise ValueError('Twelve receiving references are required')
    banks=add_mixtures(adapt(query,calibration,ref_y,base,shapes),weights)
    local=('local_median','local_current_ridge_level','local_all_ridge_change','corr_persistence')
    members={
        'recipient_gate':('conditional_horizon',*local,'conditional_level_quantile_boost'),
        'conventional_gate':('historical_horizon',*local,'corr_level_quantile_boost')}
    fitting={k:[] for k in members}
    # Each pseudo-query loses its own outcome, while the other 11 cells stay available.
    for i,held in enumerate(ordered):
        keep=np.arange(len(ordered))!=i
        partial=add_mixtures(adapt(query,ordered[keep],ref_y[keep],base,shapes),weights)
        for family,names in members.items():
            fitting[family].append(np.stack([partial[k][held] for k in names]))
    for family,names in members.items():
        w=calibration_weights(np.stack(fitting[family],axis=1),ref_y)
        banks[family]=np.einsum('mh,mnh->nh',w,np.stack([banks[k] for k in names]))
    return banks


def run(folder,panels):
    history=np.load(folder/'apc_multi_history.npz')
    wx=folder/'apc_multi_weights.json'
    if not wx.exists():wx.write_text(json.dumps(train(history,None),indent=2)+'\n')
    weights=json.loads(wx.read_text())
    for assay in panels:
        inputs,refs=(np.load(folder/f'{assay}_{part}.npz') for part in ('pilots','reference'))
        ids,groups,q,cal=(inputs[k] for k in ('ids','groups','x','cal'))
        np.testing.assert_array_equal(ids[cal],refs['ids']);np.testing.assert_array_equal(groups[cal],refs['groups'])
        full={}
        for arm in np.unique(groups):
            same=groups==arm
            future=refs['y'][refs['groups']==arm]
            curves,shapes=expected_curves(history['x'],history['y'],history['groups'],q[same],None)
            bank=receiver_bank(q[same],cal[same],future,curves,shapes,weights)
            for k,v in bank.items():full.setdefault(k,np.empty((len(ids),future.shape[1])))[same]=v
        names=sorted(full)
        path=folder/f'{assay}_predictions.npz'
        np.savez_compressed(path,ids=ids[~cal],groups=groups[~cal],methods=names,p=np.stack([full[k][~cal] for k in names]))
        receipt={'predictions':hashlib.sha256(path.read_bytes()).hexdigest(),'n':int((~cal).sum()),'methods':len(names)}
        (folder/f'{assay}_seal.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print('sealed',assay,receipt,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path)
    parser.add_argument('panels',nargs='+')
    a=parser.parse_args();run(a.folder,a.panels)
