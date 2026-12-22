"""Predict replicate-level CDK2 changes from siRNA and CDK4/6-inhibitor contrasts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def models(reference):
    # Rows are inhibitors; columns are untreated siRNA controls, p21 KD and p27 KD.
    reference=np.asarray(reference,float)
    if reference.shape!=(2,3) or not np.isfinite(reference).all():
        raise ValueError('Two inhibitors and three siRNA conditions are required')
    off=reference[::-1,:]
    means=reference.mean(axis=1,keepdims=True)
    additive=means+reference.mean(axis=0)-reference.mean()
    intact=reference[:,[0,2]].mean(axis=1)
    p21_effect=reference[:,1]-intact
    calibrated_p21=.5*(p21_effect+p21_effect.mean())
    p27_difference=reference[:,2]-reference[:,0]
    calibrated_p27=.5*(p27_difference+p27_difference.mean())
    return {
        'p21_coupling':np.column_stack((intact-.25*calibrated_p27,intact+calibrated_p21,intact+.25*calibrated_p27)),
        'full_p27_contrast':np.column_stack((intact-.5*calibrated_p27,intact+calibrated_p21,intact+.5*calibrated_p27)),
        'strict_p21_only':np.column_stack((intact,intact+calibrated_p21,intact)),
        'own_condition':reference,'other_inhibitor':off,
        'condition_mean':np.broadcast_to(reference.mean(axis=0),reference.shape),
        'centered_other_inhibitor':off-off.mean(axis=1,keepdims=True)+means,'equal_additive':additive,
        'half_additive':.5*(reference+additive),
        'condition_median':np.broadcast_to(np.median(reference,axis=0),reference.shape),
        'inhibitor_mean':np.broadcast_to(means,reference.shape),
        'no_change':np.zeros_like(reference)}


def extract(workbook,folder):
    from openpyxl import load_workbook
    book=load_workbook(workbook,read_only=True,data_only=True)
    matrices=[]
    for sheet,prefix in [('Fig 4d','Palbo'),('Fig S4e','Ribo')]:
        header,*rows=book[sheet].values
        if tuple(header)!=(prefix+' si-Cntrl',prefix+' si-p21',prefix+' si-p27'):
            raise ValueError('Unexpected replicate table headers')
        values=np.asarray(rows,float)
        if values.shape!=(3,3) or not np.isfinite(values).all():raise ValueError('Unexpected replicates')
        matrices.append(values)
    book.close()
    values=np.stack(matrices)
    np.save(folder/'coupling_reference.npy',values[:,0,:])
    np.save(folder/'coupling_held.npy',values[:,1:,:])


def freeze(folder):
    bank=models(np.load(folder/'coupling_reference.npy'))
    path=folder/'coupling_forecasts.npz'
    np.savez_compressed(path,methods=sorted(bank),p=np.stack([bank[method] for method in sorted(bank)]))
    (folder/'coupling_seal.json').write_text(json.dumps({'predictions':hashlib.sha256(path.read_bytes()).hexdigest()})+'\n')


def score(folder):
    path=folder/'coupling_forecasts.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=json.loads((folder/'coupling_seal.json').read_text())['predictions']:
        raise ValueError('Predictions changed after freezing')
    forecasts,observed=np.load(path),np.load(folder/'coupling_held.npy')
    names=forecasts['methods'].tolist()
    report={}
    for name,p in zip(names,forecasts['p']):
        e=abs(p[:,None]-observed).mean(axis=-1)
        p21=np.sign(p[:,1]-p[:,[0,2]].mean(-1))[:,None]
        actual=np.sign(observed[:,:,1]-(observed[:,:,0]+observed[:,:,2])/2)
        order=(np.argsort(observed,axis=-1)==np.argsort(p,axis=-1)[:,None]).all(-1)
        # Exact ordering requires distinct predictions for all three conditions.
        order&=np.array([len(set(row))==3 for row in p])[:,None]
        report[name]={'mae':float(e.mean()),'replicate_mae':e.tolist(),'correct_full_rank':int(order.sum()),
                      'correct_p21_contrast':int((p21==actual).sum())}
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('extract','freeze','score'));parser.add_argument('folder',type=Path)
    parser.add_argument('--workbook',type=Path)
    a=parser.parse_args()
    if a.stage=='extract':extract(a.workbook,a.folder)
    elif a.stage=='freeze':freeze(a.folder)
    else:(a.folder/'coupling_scores.json').write_text(json.dumps(score(a.folder),indent=2)+'\n')
