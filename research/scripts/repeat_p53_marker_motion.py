"""Audit causal p53 nuclear tracking using reciprocal matches of the nuclear marker only."""
import argparse
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.io import loadmat
from scipy.spatial.distance import cdist
from repeat_p53_irradiation import grid
from repeat_p53_native_field import block_mean,read_frame,segment
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz

PATCH=12
RADIUS=13


def sums(part,side):
    summed=np.pad(part,((1,0),(1,0))).cumsum(axis=0).cumsum(axis=1)
    return summed[side:,side:]-summed[:-side,side:]-summed[side:,:-side]+summed[:-side,:-side]


def align(before,after,point):
    y,x=point
    r=PATCH+RADIUS
    if y<r or x<r or y+r>=before.shape[0] or x+r>=before.shape[1]:return None
    local=before[y-PATCH:y+PATCH+1,x-PATCH:x+PATCH+1].astype(float)
    local-=local.mean()
    search=after[y-r:y+r+1,x-r:x+r+1].astype(float)
    window_power=np.maximum(sums(search**2,2*PATCH+1)-sums(search,2*PATCH+1)**2/local.size,0)
    denom=np.sqrt(np.sum(local**2)*window_power)
    cc=signal.correlate(search,local,mode="valid",method="fft")
    cc=np.divide(cc,denom,out=np.full_like(cc,-1),where=denom>1e-8)
    peak=np.unravel_index(cc.argmax(),cc.shape)
    if cc[peak]<.65:return None
    return point+np.asarray(peak)-RADIUS


def link_one(before,after,point):
    new=align(before,after,point)
    if new is None:return None
    revisit=align(after,before,new)
    if revisit is None or np.linalg.norm(point-revisit)*2>3:return None
    return new


def next_frame(before,after,positions,live,centroids=None):
    new=positions.copy();still=live.copy()
    for i in np.flatnonzero(live):
        proposal=link_one(before,after,positions[i])
        if proposal is None:still[i]=False
        else:new[i]=proposal
    valid=np.flatnonzero(still)
    if centroids is not None and len(centroids) and len(valid):
        distances=cdist(new[valid]*2+.5,centroids)
        nearest=distances.argmin(axis=1);ordered=np.sort(distances,axis=1)
        clear=ordered[:,0]<=12
        if ordered.shape[1]>1:clear&=(ordered[:,1]-ordered[:,0]>=4)
        new[valid[clear]]=np.rint((centroids[nearest[clear]]-.5)/2).astype(int)
    if len(valid)>1:
        distances=cdist(new[valid],new[valid]);np.fill_diagonal(distances,np.inf)
        still[valid[distances.min(axis=1)*2<=8]]=False
    return new,still


def nuclear_disk(frame,centers):
    # Source TIFF origin is zero-based here. Half-pixel block centers correspond to the original 2x2 square.
    y,x=np.ogrid[-8:9,-8:9];mask=(y-.5)**2+(x-.5)**2<=8**2
    return np.array([frame[2*r-8:2*r+9,2*c-8:2*c+9][mask].mean() for r,c in centers])


def project(directory,recenter=False):
    dest=directory.parent/"irradiation";group="darmstadt_p45_recenter" if recenter else "darmstadt_p45_motion"
    early_checks=directory/"p45_earlier_frames.sha256"
    for line in early_checks.read_text().splitlines():
        expected,name=line.split("  ",1)
        if digest(directory/name)!=expected:raise ValueError("An original earlier frame changed")
    native=loadmat(directory/"fovs4exampleCell.mat",simplify_cells=True);ref=native["x"]==45
    original=np.stack([native["h1"][ref,:]-1,native["w1"][ref,:]-1],axis=2)
    first=read_frame(directory,25);centers,_=segment(first)
    positions=np.rint((centers-.5)/2).astype(int);live=np.ones(len(positions),dtype=bool)
    ids=np.array([f"{group}_{idx:04d}" for idx in range(len(positions))]);hist=[];counts=[];accuracy=[]
    distance=cdist(original[:,24],centers)
    idx=distance.argmin(axis=1)
    unambiguous=(distance.min(axis=1)<=10)&np.array([np.sum(idx==i)==1 for i in idx])
    previous=block_mean(first)
    for frame in range(25,74):
        if frame>25:
            native_marker=read_frame(directory,frame);marker=block_mean(native_marker)
            centroids=segment(native_marker)[0] if recenter else None
            positions,live=next_frame(previous,marker,positions,live,centroids);previous=marker
        # A boundary disk must fit in the image. Segment borders and motion search can have different margins.
        live&=(positions.min(axis=1)>=4)&(positions[:,0]<previous.shape[0]-5)&(positions[:,1]<previous.shape[1]-5)
        signal=np.full(len(live),np.nan)
        if (directory/"P45_p53"/f"calibrate2-P45.{frame:03d}.TIF").is_file() and live.any():
            signal[live]=nuclear_disk(read_frame(directory,frame,True),positions[live])
        hist.append(signal);counts.append((frame,int(live.sum())))
        examine=unambiguous&live[idx]
        error=np.linalg.norm(positions[idx[examine]]*2+.5-original[examine,frame-1],axis=1)
        accuracy.append(dict(frame=frame,original_references=len(idx),initial_matches=int(unambiguous.sum()),
            matched=int(examine.sum()),within_10_pixels=int(np.sum(error<=10)),median_error=float(np.median(error)) if len(error) else None))
    z,eligible=grid(np.stack(hist,axis=1),np.arange(360,1081,15))
    last=accuracy[-1];qualified=(last["matched"]>=15 and last["within_10_pixels"]>=.9*last["matched"] and len(z)>=20)
    cert=dict(eligible=int(len(z)),source_rows=len(ids),counts=counts,accuracy=accuracy,qualified=qualified,
          earlier_frames=digest(early_checks),implementation=digest(Path(__file__)))
    if qualified:
        packet=dest/(group+"_early.npz");f=np.repeat(group,len(z))
        save_npz(packet,dict(ids=ids[eligible],cell=ids[eligible],field=f,early=z))
        track=dest/(group+"_tracking.npz");save_npz(track,dict(ids=ids,live=live,positions=positions,eligible=eligible))
        cert.update(sha256=digest(packet),tracking=digest(track),alignment="paper_clock",native_period=15,target_minutes=1200)
    save_json(dest/(group+"_source.json"),cert)
    print("Native motion tracker",len(z),last,qualified,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("directory",type=Path);cli.add_argument("--recenter",action="store_true");args=cli.parse_args();project(args.directory,args.recenter)
