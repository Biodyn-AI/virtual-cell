"""Measure p53 directly from native reporter pixels, tracking independently of p53 and future cells."""
import argparse
from pathlib import Path
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from skimage.filters import threshold_otsu
from skimage.segmentation import watershed
import tifffile
from repeat_p53_irradiation import grid
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz


def block_mean(a):
    rows,cols=a.shape
    return a.reshape(rows//2,2,cols//2,2).mean(axis=(1,3),dtype=np.float32)


def segment(marker):
    # Apply the same nuclear-marker procedure to every native field. p53 never identifies a nucleus.
    reduced=block_mean(marker)
    smooth=ndimage.gaussian_filter(reduced,1.)
    signal=smooth-ndimage.gaussian_filter(reduced,22.)
    positive=np.maximum(signal,0)
    if positive.max()==0:return np.empty((0,2)),np.zeros(signal.shape,dtype=np.int32)
    nuclear=ndimage.binary_fill_holes(signal>max(.55*threshold_otsu(positive),1.))
    distance=ndimage.distance_transform_edt(nuclear)
    peaks=(distance>=3)&(distance==ndimage.maximum_filter(distance,size=13))
    seeds,_=ndimage.label(peaks)
    labels=watershed(-distance,seeds,mask=nuclear)
    edges=np.unique(np.r_[labels[0],labels[-1],labels[:,0],labels[:,-1]])
    area=np.bincount(labels.ravel())
    valid=np.flatnonzero((area>=40)&(area<=1150))
    valid=np.setdiff1d(valid,np.r_[0,edges])
    positions=np.array(ndimage.center_of_mass(nuclear,labels,valid)).reshape(-1,2)
    order=np.lexsort((positions[:,1],positions[:,0])) if len(positions) else np.array([],dtype=int)
    reorder=np.zeros(len(area),dtype=np.int32);reorder[valid[order]]=np.arange(1,len(valid)+1)
    return 2*positions[order]+.5,reorder[labels]


def match(previous,current):
    # A track terminates on an ambiguous or missing step. It cannot be revived by later observations.
    assigned=np.full(len(previous),-1,dtype=int)
    if not len(current) or not len(previous):return assigned
    distances=cdist(previous,current)
    cost=np.where(distances<=28,distances,1e5)
    ii,jj=linear_sum_assignment(cost)
    for i,j in zip(ii,jj,strict=True):
        d=distances[i,j]
        competing_previous=np.count_nonzero(distances[:,j]<d+4)
        competing_current=np.count_nonzero(distances[i,:]<d+4)
        if d<=28 and competing_previous==1 and competing_current==1:assigned[i]=j
    return assigned


def read_frame(directory,number,reporter=False):
    channel,prefix=("p53","calibrate2") if reporter else ("marker","calibrated")
    path=directory/f"P45_{channel}"/f"{prefix}-P45.{number:03d}.TIF"
    return tifffile.imread(path)


def project(directory):
    dest=directory.parent/"irradiation";group="darmstadt_p45_native"
    checks=directory/"p45_earlier_frames.sha256"
    for line in checks.read_text().splitlines():
        expected,name=line.split("  ",1)
        if digest(directory/name)!=expected:raise ValueError("Native frame digest differs")
    histories=[];counts=[];running=None;last=None
    for frame in range(25,74):
        coords,mask=segment(read_frame(directory,frame))
        if running is None:
            running=np.arange(len(coords))
            ids=np.array([f"{group}_{idx:04d}" for idx in running])
        else:
            active=np.flatnonzero(running>=0)
            all_links=match(last,coords)
            running[active]=all_links[running[active]]
        values=np.full(len(running),np.nan);active=np.flatnonzero(running>=0)
        if (directory/"P45_p53"/f"calibrate2-P45.{frame:03d}.TIF").is_file() and len(coords):
            reporter=block_mean(read_frame(directory,frame,True))
            by_region=ndimage.mean(reporter,mask,np.arange(1,len(coords)+1))
            values[active]=by_region[running[active]]
        histories.append(values);counts.append((frame,len(coords),len(active)));last=coords
    early,eligible=grid(np.stack(histories,axis=1),np.arange(360,1081,15))
    fields=np.repeat(group,eligible.sum())
    if not len(early) or not np.all(running[eligible]>=0):raise ValueError("No complete earlier trajectories")
    # Keep the entire last-frame population for correct competition for a later association.
    save_npz(dest/(group+"_tracking.npz"),dict(all_ids=ids,eligible=eligible,assignment=running,centers=last))
    packet=dest/(group+"_early.npz")
    save_npz(packet,dict(ids=ids[eligible],cell=ids[eligible],field=fields,early=early))
    save_json(dest/(group+"_source.json"),dict(alignment="paper_clock",source_rows=len(ids),eligible=int(eligible.sum()),
       fields=1,native_start=0,native_period=15,target_native_index=80,target_minutes=1200,sha256=digest(packet),
       tracking=digest(dest/(group+"_tracking.npz")),frames_sha256=digest(checks),counts=counts,issuer=digest(Path(__file__))))
    print("Genuine irradiated field",len(ids),"initial detections,",len(early),"complete measured histories",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("directory",type=Path);project(cli.parse_args().directory)
