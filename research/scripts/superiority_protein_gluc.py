"""Learn protein-specific shrinkage on disjoint DIA donors, then test the sealed GluC assay."""
import argparse
import io
import json
from pathlib import Path
import sys
import numpy as np
from scipy import linalg

from multitask_protein import bootstrap, sha
from superiority_protein import banks, normalized_pilots, weights_mae
from superiority_protein_external import calibrate, concordance, normal_name, observed


METHODS=('transfer_stack','augmented_direct_stack','rankx_normy_interaction_5_latent48',
         'rankx_normy_interaction_1_latent12','rawx_normy_interaction_5_latent48','rankx_normy_gauss_1_latent48')


def target_weights(predictions,y):
    # Solve a simplex-constrained regression separately for each protein, with
    # a penalty relative to the typical spread between that protein's candidates.
    sd=np.maximum(np.nanstd(y,axis=0),.1)
    pooled=weights_mae(predictions,y,sd)
    baseline=np.einsum('m,mnt->nt',pooled,predictions)
    err=np.nan_to_num(baseline-y)
    diff=np.where(np.isfinite(y)[None],predictions-baseline,0)
    gram=np.einsum('mnt,knt->tmk',diff,diff)
    linear=np.einsum('mnt,nt->tm',diff,err)
    count=np.isfinite(y).sum(0)
    span=np.trace(gram,axis1=1,axis2=2)/(len(pooled)*np.maximum(1,count))
    penalty=80*np.maximum(span,1e-10)
    gram+=penalty[:,None,None]*np.eye(len(pooled))
    linear-=penalty[:,None]*pooled
    step=1/np.maximum(np.linalg.eigvalsh(gram)[:,-1],1e-15)
    w=np.tile(pooled,(y.shape[1],1));old=w
    for i in range(160):
        point=w+i/(i+3)*(w-old)
        nxt=point-step[:,None]*(np.einsum('tij,tj->ti',gram,point)+linear)
        order=np.sort(nxt,axis=1)[:,::-1]
        cut=(np.cumsum(order,axis=1)-1)/np.arange(1,len(pooled)+1)
        ix=(order>cut).sum(axis=1)-1
        old,w=w,np.maximum(nxt-cut[np.arange(len(ix)),ix,None],0)
    weights=.75*w.T+.25*pooled[:,None]
    target_loss=np.nanmean(np.abs(predictions-y),axis=1)
    return pooled,weights,target_loss


def prepare(folder,old):
    import pandas as pd
    import openpyxl
    root=folder/'gluc';root.mkdir(exist_ok=True)
    a=np.load(folder/'external/inputs.npz');r=np.load(folder/'rppa/inputs.npz')
    ep=np.load(folder/'external/forecasts.npz')
    m=pd.read_csv(old/'source/Model.csv').dropna(subset=['CCLEName','PatientID'])
    keys={}
    for v in m.itertuples():
        for label in (v.CellLineName,v.StrippedCellLineName,v.CCLEName.split('_')[0]):
            keys.setdefault(normal_name(label),set()).add(v.PatientID)
    wb=openpyxl.load_workbook(folder/'source/frejno_proteins.xlsx',read_only=True,data_only=True)
    families=set()
    for tab in ('NCI60 Trypsin','CRC65 Trypsin','NCI60 GluC'):
        for name in list(next(wb[tab].values))[1:]:
            families.update(keys.get(normal_name(name),set()))
    wb.close()
    keep=~np.isin(r['donor'],list(families)); held=a['panel']=='NCI60'
    if (set(a['history'])|set(a['aux'])|set(r['donor'][keep]))&set(a['donor']):
        raise ValueError('Historical/screen donor overlap')
    if set(r['donor'][keep])&(set(a['history'])|set(a['aux'])):
        raise ValueError('A second-stage donor was present in the base fit')
    original=np.load(folder/'rppa/held.npz')
    np.testing.assert_array_equal(original['project'],r['project'])
    d={k:a[k] for k in ('x','y','t','ay','at','z','az','target','pilot','history','aux')}
    d.update(hx=r['xt'][keep],hy=original['y'][keep],ht=r['tt'][keep],history2=r['donor'][keep],
             test=a['xt'][held],tt=a['tt'][held],donor=a['donor'][held],original=a['original'][held],cal=a['cal'][held],
             qstack=np.stack([ep[k][held] for k in METHODS]),full_names=ep['weight_names'],full_w=ep['weight_values'],
             direct_names=ep['direct_names'],direct_w=ep['direct_values'])
    np.savez_compressed(root/'inputs.npz',**d)
    print('second history',keep.sum(),'test and calibration',held.sum(),flush=True)


def fit(inputs,output):
    a=np.load(inputs)
    # Only the second historical cohort has target abundance present in this process.
    q=np.vstack((a['hx'],a['test']));t=np.r_[a['ht'],a['tt']]
    p=banks(a['x'],a['y'],a['t'],q,t,a['ay'],a['at'],a['z'],a['az'])
    p['transfer_stack']=sum(w*p[k] for k,w in zip(a['full_names'],a['full_w'])).astype(np.float32)
    p['augmented_direct_stack']=sum(w*p[k] for k,w in zip(a['direct_names'],a['direct_w'])).astype(np.float32)
    hist=np.stack([p[k][:len(a['hx'])] for k in METHODS])
    qbank=np.stack([p[k][len(a['hx']):] for k in METHODS])
    if not np.allclose(qbank,a['qstack'],rtol=0,atol=2e-5):raise ValueError('Disjoint source fits did not reproduce sealed Frejno forecasts')
    pooled,w,loss=target_weights(hist,a['hy'])
    best=np.argmin(np.mean(loss/np.nanstd(a['hy'],axis=0),axis=1));local=np.argmin(loss,axis=0)
    forecasts=dict(target_meta=np.einsum('mt,mnt->nt',w,qbank),pooled_meta=np.einsum('m,mnt->nt',pooled,qbank),
                   chosen_one=qbank[best],chosen_by_target=qbank[local,:,np.arange(qbank.shape[2])].T,
                   equal_meta=qbank.mean(axis=0))
    np.savez_compressed(output,**forecasts,weights=w,pooled=pooled,best=np.array(METHODS[best]),methods=np.array(METHODS))


def score(folder):
    import openpyxl
    r=folder/'gluc'
    seal=json.loads((r/'seal.json').read_text())
    for k,v in seal.items():
        if sha(r/k)!=v:raise ValueError('Unsealed orthogonal-assay forecast')
    a=np.load(r/'inputs.npz');pred=np.load(r/'forecasts.npz');base=np.load(folder/'external/forecasts.npz')
    src=np.load(folder/'external/inputs.npz');use=src['panel']=='NCI60';cal=a['cal'];held=~cal
    np.testing.assert_array_equal(src['donor'][use],a['donor'])
    all_pred={k:base[k][use].astype(float) for k in base.files if k not in ('weight_names','weight_values','direct_names','direct_values')}
    all_pred.update({k:pred[k] for k in ('target_meta','pooled_meta','chosen_one','chosen_by_target','equal_meta')})
    wb=openpyxl.load_workbook(folder/'source/frejno_proteins.xlsx',read_only=True,data_only=True)
    y=observed(wb,'NCI60',a['original'],a['target'],'GluC');wb.close()
    valid=np.isfinite(y[cal]).sum(0)>=4
    ranks=np.isfinite(y).sum(0)>=5
    scale=np.maximum(np.nanstd(y[cal][:,valid],axis=0),.1)
    yy=y[held][:,valid];cy=y[cal][:,valid];calibrated={};acc={};within={}
    for k,v in all_pred.items():
        calibrated[k]=calibrate(v[cal][:,valid],cy,v[held][:,valid])
        acc[k]=concordance(v[:,ranks],y[:,ranks]);within[k]=concordance(v[:,ranks],y[:,ranks],a['tt'])
    mu=np.nanmean(cy,axis=0)
    calibrated['local_median']=np.broadcast_to(np.nanmedian(cy,axis=0),yy.shape)
    calibrated['local_mean']=np.broadcast_to(mu,yy.shape)
    x,q=normalized_pilots(a['test'][cal],a['test'][held],False)
    residual=np.nan_to_num(cy-mu)/np.maximum(.3,np.isfinite(cy).mean(axis=0))
    for reg in (1,5,20):
        calibrated[f'local_ridge_{reg}']=mu+(q@x.T/x.shape[1])@linalg.solve(x@x.T/x.shape[1]+reg*np.eye(len(x)),residual,assume_a='pos')
    names=list(calibrated);loss=np.array([np.nanmean(abs(v-yy)/scale,axis=1) for v in calibrated.values()]);mae=loss.mean(1)
    idx=names.index('target_meta'); controls=[i for i in range(len(names)) if i!=idx]
    best=min(controls,key=lambda i:mae[i]);gains={}
    for name in ('transfer_stack','previous_specialist','augmented_direct_stack','pooled_meta',names[best]):
        j=names.index(name)
        gains[name]=dict(gain=float(mae[j]-mae[idx]),ci95=bootstrap(loss,a['donor'][held],idx,[j]))
    d=dict(history2=len(a['hx']),received=len(y),calibration=int(cal.sum()),n_held=int(held.sum()),
           measured=int(np.isfinite(yy).sum()),rank_targets=int(ranks.sum()),magnitude_targets=int(valid.sum()),
           mae=dict(zip(names,mae.tolist())),ordering=acc,within_lineage_ordering=within,gains=gains,
           strongest=names[best],ci_reselected=bootstrap(loss,a['donor'][held],idx,controls))
    np.savez_compressed(r/'held.npz',y=y,targets=a['target'],original=a['original'])
    np.savez_compressed(r/'calibrated.npz',truth=yy,scale=scale,targets=a['target'][valid],original=a['original'][held],**calibrated)
    (r/'scores.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print(d['n_held'],d['mae']['target_meta'],d['strongest'],d['gains'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('prepare','stream','seal','score'));p.add_argument('folder',nargs='?',type=Path);p.add_argument('--old',type=Path)
    opt=p.parse_args()
    if opt.stage=='stream':fit(io.BytesIO(sys.stdin.buffer.read()),sys.stdout.buffer)
    elif opt.stage=='prepare':prepare(opt.folder,opt.old)
    elif opt.stage=='seal':
        d=opt.folder/'gluc'
        (d/'seal.json').write_text(json.dumps({k:sha(d/k) for k in ('inputs.npz','forecasts.npz')},indent=2)+'\n')
    else:score(opt.folder)
