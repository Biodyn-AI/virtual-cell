"""Refit APC/C transfer in compatible fluorescence units and predict independent RPE1 trajectories."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from superiority_time_apc import receiver_bank
from superiority_time_replication import train
from superiority_time_release import expected_curves


def units(x):
    return float(np.median(x)),max(float(np.subtract(*np.quantile(x,[.75,.25]))),1e-6)


def normalize_history(history):
    h={k:np.copy(history[k]) for k in ('x','y','ids','groups')}
    for arm in np.unique(h['groups']):
        take=h['groups']==arm
        mid,scale=units(h['x'][take])
        h['x'][take]=(h['x'][take]-mid)/scale
        h['y'][take]=(h['y'][take]-mid)/scale
    return h


def run(folder,panels):
    hist=np.load(folder/'apc_multi_history.npz')
    calibration=normalize_history(hist)
    newpath=folder/'rpe_multi_weights.json'
    if not newpath.exists():newpath.write_text(json.dumps(train(calibration,None),indent=2)+'\n')
    weights=[json.loads((folder/'apc_multi_weights.json').read_text()),json.loads(newpath.read_text())]
    for panel in panels:
        inputs,refs=(np.load(folder/f'{panel}_{piece}.npz') for piece in ('pilots','reference'))
        ids,groups,x,cal=(inputs[k] for k in ('ids','groups','x','cal'))
        np.testing.assert_array_equal(ids[cal],refs['ids']);np.testing.assert_array_equal(groups[cal],refs['groups'])
        full={};keep=np.zeros(len(ids),bool);excluded={}
        for arm in np.unique(groups):
            same=groups==arm;q=x[same];ref=cal[same];future=refs['y'][refs['groups']==arm]
            if (np.isfinite(future).sum(0)<3).any():
                excluded[str(arm)]='Fewer than three references for leave-one-reference-out';continue
            keep[same]=True
            for i,h in enumerate((hist,calibration)):
                mid,scale=units(q) if i else (0.,1.)
                early=(q-mid)/scale;observed=(future-mid)/scale
                baseline,shape=expected_curves(h['x'],h['y'],h['groups'],early,None)
                local=receiver_bank(early,ref,observed,baseline,shape,weights[i])
                prefix='scaled_' if i else 'raw_'
                for k,v in local.items():
                    full.setdefault(prefix+k,np.empty((len(x),2)))[same]=mid+scale*v
            velocity=q[:,2:3]+(q[:,2:3]-q[:,:1])/4*np.array([3.,6.])
            for k,v in [('full_velocity',velocity),('corrected_full_velocity',velocity+np.nanmedian(future-velocity[ref],axis=0))]:
                full.setdefault(k,np.empty((len(x),2)))[same]=v
        names=sorted(full)
        path=folder/f'{panel}_predictions.npz'
        np.savez_compressed(path,ids=ids[keep&~cal],groups=groups[keep&~cal],methods=names,p=np.stack([full[k][keep&~cal] for k in names]))
        receipt={'predictions':hashlib.sha256(path.read_bytes()).hexdigest(),'n':int((keep&~cal).sum()),'methods':len(names),'excluded':excluded}
        (folder/f'{panel}_seal.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print('sealed',panel,receipt,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path);parser.add_argument('panels',nargs='+')
    a=parser.parse_args();run(a.folder,a.panels)
