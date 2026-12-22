"""Enroll using only the blue nuclear marker, then audit the two optical readout identities."""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from scipy import ndimage
from repeat_p53_native_field import block_mean,segment,match
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def paired_similarity(red,green,p21,p53):
    def normalize(x):
        centered=x-x.mean(axis=1)[:,None];return centered/np.maximum(np.linalg.norm(centered,axis=1)[:,None],1e-12)
    a=normalize(red)@normalize(p21).T;b=normalize(green)@normalize(p53).T
    scores=np.minimum(a,b);order=np.argsort(scores,axis=1)[:,-2:];idx=order[:,-1];other=order[:,0];ii=np.arange(len(red));best=scores[ii,idx]
    return dict(matched_source_column=idx.tolist(),matched_minimum_correlation=best.tolist(),margin=(best-scores[ii,other]).tolist(),p21=a[ii,idx].tolist(),p53=b[ii,idx].tolist())


def project(folder):
    all_red=[];all_green=[];history=[];records=[];last=None;assignment=None;output=folder/'early_optical.npz'
    for i in range(15,61):
        f=folder/'earlier_frames'/f'frame{i:03d}.png'
        frame=np.asarray(Image.open(f).convert('RGB'));coords,mask=segment(frame[:,:,2]);all_ids=np.arange(len(coords))
        if assignment is None:assignment=all_ids.copy();ids=np.array([f'wt_movie_track{k:03d}' for k in all_ids])
        else:
            active=np.flatnonzero(assignment>=0);links=match(last,coords);assignment[active]=links[assignment[active]]
        active=np.flatnonzero(assignment>=0)
        if i%3==0:
            for k,history_list in ((0,all_red),(1,all_green)):
                values=np.full(len(ids),np.nan);observed=ndimage.mean(block_mean(frame[:,:,k]),mask,all_ids+1);values[active]=observed[assignment[active]];history_list.append(values)
        history.append(dict(frame=i,hash=digest(f),marker_regions=len(coords),remaining=len(active)));last=coords
    red=np.stack(all_red,axis=1);green=np.stack(all_green,axis=1);eligible=np.isfinite(red).all(axis=1)&np.isfinite(green).all(axis=1)
    if not np.all((assignment>=0)==eligible):raise ValueError('Track and measurement rosters diverge')
    save_npz(output,dict(ids=ids[eligible],red=red[eligible],green=green[eligible],minutes=np.arange(1,17)*60))
    tracking=folder/'tracking.npz';save_npz(tracking,dict(all_ids=ids,eligible=eligible,assignment=assignment,centers=last));refs=folder.parent/'p21_paired_5gy';mapping={}
    for t in (24,20):
        with np.load(refs/f'darmstadt_wt_{t}_early.npz',allow_pickle=False) as x:
            for swapped in (False,True):
                inputs=(green[eligible],red[eligible]) if swapped else (red[eligible],green[eligible]);key=f'{t}_'+('green_p21' if swapped else 'red_p21');mapping[key]=paired_similarity(*inputs,x['early'],x['upstream'])
    save_json(folder/'projection.json',dict(earlier=digest(output),tracking=digest(tracking),counts=history,optical_assignment=mapping,initial=len(ids),enrolled=int(sum(eligible))))
    for k,v in mapping.items():
        corr=np.array(v['matched_minimum_correlation']);marg=np.array(v['margin']);print(k,len(corr),np.round(np.quantile(corr,[0,.25,.5,.75,1]),3),int(np.sum((corr>.93)&(marg>.02))),flush=True)


if __name__=='__main__':project(Path(sys.argv[1]))
