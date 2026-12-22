"""Use optical nuclear-marker appearance for forward/backward frame matching in the published field."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from scipy import ndimage,signal
from scipy.spatial.distance import cdist
from repeat_p53_native_field import block_mean,segment
from repeat_p21_paired_radiation_movie import paired_similarity
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def patch(image,center,r):
    y,x=np.rint(center).astype(int)
    if y-r<0 or x-r<0 or y+r>=image.shape[0] or x+r>=image.shape[1]:return None
    return image[y-r:y+r+1,x-r:x+r+1]


def best_patch(previous,current,pos,guess):
    r=7;radius=12;a=patch(previous,pos,r);b=patch(current,guess,r+radius)
    if a is None or b is None:return None
    a=a-a.mean();norm=np.linalg.norm(a)
    if norm<4.:return None
    # Normalized correlation corrects additive background and global channel exposure changes.
    kernels=np.ones_like(a);total=signal.correlate(b,kernels,mode='valid',method='fft');squares=signal.correlate(b*b,kernels,mode='valid',method='fft');dot=signal.correlate(b,a,mode='valid',method='fft')
    corr=dot/np.maximum(norm*np.sqrt(np.maximum(0.,squares-total*total/a.size)),1e-5);iy,ix=np.unravel_index(corr.argmax(),corr.shape)
    if corr[iy,ix]<.48:return None
    yy,xx=np.ogrid[:corr.shape[0],:corr.shape[1]];outside=(yy-iy)**2+(xx-ix)**2>5**2
    if np.any(outside) and corr[iy,ix]-corr[outside].max()<.035:return None
    return np.rint(guess)+[iy-radius,ix-radius]


def advance(previous,current,positions,velocities):
    dest=np.full_like(positions,np.nan)
    for i in np.flatnonzero(np.isfinite(positions[:,0])):
        start=positions[i];guess=start+.5*velocities[i];end=best_patch(previous,current,start,guess)
        if end is None:continue
        back=best_patch(current,previous,end,start)
        if back is not None and np.linalg.norm(back-start)<=2.5:dest[i]=end
    ix=np.flatnonzero(np.isfinite(dest[:,0]));dist=cdist(dest[ix],dest[ix]);np.fill_diagonal(dist,np.inf);dest[ix[(dist<6).any(axis=1)]]=np.nan
    return dest,np.where(np.isfinite(dest),dest-positions,0)


def core(reporter,positions):
    result=np.full(len(positions),np.nan);yy,xx=np.ogrid[-3:4,-3:4];disc=xx*xx+yy*yy<=9
    for i in np.flatnonzero(np.isfinite(positions[:,0])):result[i]=patch(reporter,positions[i],3)[disc].mean()
    return result


def project(folder):
    red=[];green=[];counts=[];previous=None;out=folder/'appearance_early.npz'
    for frame in range(15,61):
        path=folder/'earlier_frames'/f'frame{frame:03d}.png';rgb=np.asarray(Image.open(path).convert('RGB'));blue=block_mean(rgb[:,:,2]);marker=ndimage.gaussian_filter(blue,.7)
        if previous is None:
            pos=segment(rgb[:,:,2])[0]/2-.25;velocity=np.zeros_like(pos);ids=np.array([f'wt_appearance_{i:03d}' for i in range(len(pos))])
        else:pos,velocity=advance(previous,marker,pos,velocity)
        if frame%3==0:red.append(core(block_mean(rgb[:,:,0]),pos));green.append(core(block_mean(rgb[:,:,1]),pos))
        counts.append([frame,int(np.isfinite(pos[:,0]).sum())]);previous=marker
    red=np.stack(red,axis=1);green=np.stack(green,axis=1);eligible=np.isfinite(red).all(axis=1)&np.isfinite(green).all(axis=1)
    save_npz(out,dict(ids=ids[eligible],red=red[eligible],green=green[eligible],minutes=np.arange(1,17)*60));tracking=folder/'appearance_tracking.npz';save_npz(tracking,dict(all_ids=ids,eligible=eligible,positions=pos,velocity=velocity));mapping={}
    for c in (24,20):
        with np.load(folder.parent/'p21_paired_5gy'/f'darmstadt_wt_{c}_early.npz') as recv:
            for k,channels in [('red_p21',(red,green)),('green_p21',(green,red))]:
                compare=paired_similarity(channels[0][eligible],channels[1][eligible],recv['early'],recv['upstream']);idx=np.array(compare['matched_source_column']);mask=(np.array(compare['matched_minimum_correlation'])>.93)&(np.array(compare['margin'])>.02);unique,n=np.unique(idx[mask],return_counts=True);mask&=np.isin(idx,unique[n==1]);compare['qualified']=mask.tolist();mapping[f'{c}_{k}']=compare;print(c,k,int(mask.sum()),len(idx),float(np.median(compare['matched_minimum_correlation'])))
    save_json(folder/'appearance_projection.json',dict(earlier=digest(out),tracker=digest(tracking),counts=counts,mapping=mapping))


if __name__=='__main__':project(Path(sys.argv[1]))
