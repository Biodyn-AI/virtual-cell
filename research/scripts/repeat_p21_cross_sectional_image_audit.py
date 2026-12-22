"""Link published Zurich cell identities to independently measured raw blue-channel nuclei."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.stats import rankdata,spearmanr
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json


def sample(a,y,x):
    return ndimage.map_coordinates(a,np.array([y,x]),order=1,mode='constant',cval=np.nan)


def translate(frame,y,x,radius):
    # The DAPI ridge in a core should be brighter than the surrounding annulus.
    # No published DNA or p21 intensity is used in estimating this translation.
    smooth=ndimage.gaussian_filter(frame.astype(np.float32),5)
    angles=np.arange(8)*np.pi/4
    def objective(dy,dx):
        cy=y+dy;cx=x+dx;center=sample(smooth,cy,cx);outer=np.stack([sample(smooth,cy+1.4*radius*np.sin(t),cx+1.4*radius*np.cos(t)) for t in angles],axis=1)
        valid=np.isfinite(center)&np.isfinite(outer).all(axis=1)
        if sum(valid)<.65*len(y):return -np.inf
        contrast=center[valid]-np.mean(outer[valid],axis=1);return float(np.median(contrast))
    best=(-np.inf,0,0)
    for step,window in ((16,256),(4,16),(1,4)):
        cy,cx=best[1:];candidates=[(objective(dy,dx),dy,dx) for dy in range(cy-window,cy+window+1,step) for dx in range(cx-window,cx+window+1,step)]
        best=max(candidates)
    return best


def core(frame,y,x,r):
    r=.5*r;out=[]
    for cy,cx,rr in zip(y,x,r,strict=True):
        if cy-rr<0 or cx-rr<0 or cy+rr>=frame.shape[0] or cx+rr>=frame.shape[1]:out.append(np.nan);continue
        left,right=int(cx-rr),int(cx+rr)+1;top,bottom=int(cy-rr),int(cy+rr)+1;yy,xx=np.ogrid[top:bottom,left:right];mask=(xx-cx)**2+(yy-cy)**2<=rr*rr
        out.append(np.asarray(frame[top:bottom,left:right])[mask].mean())
    return np.array(out)


def audit(folder):
    src=folder.parent/'sources_followup/barr_model/optical_sources';images=src/'zurich_4i_images.zip';proof=json.loads((src/'zurich_4i_images.json').read_text())
    if digest(images)!=proof['sha256']:raise ValueError('Different native acquisition')
    with (src/'zurich_analysis_parameters_iterative_staining.txt').open(newline='') as stream:
        r=csv.DictReader(stream,delimiter='\t');r.fieldnames=[s.strip() for s in r.fieldnames];rows=list(r)
    get=lambda k:np.array([float(v[k]) for v in rows]);y=get('Center Y');x=get('Center X');area=get('Area');m=get('Mean Intensity DAPI1');tot=get('Total Intensity DAPI1');radius=np.sqrt(area/np.pi);np.testing.assert_allclose(m*area,tot,rtol=1e-6);report={}
    with zipfile.ZipFile(images) as archive:
        members=[n for n in archive.namelist() if n.endswith('390 - Blue).tif')];assert len(members)==3
        for member in members:
            raw=archive.read(member);im=np.array(Image.open(io.BytesIO(raw)));contrast,dy,dx=translate(im,y,x,radius);v=core(im,y+dy,x+dx,radius);sel=np.isfinite(v)
            a=rankdata(v[sel]);b=rankdata(m[sel]);rho=float(spearmanr(a,b).statistic);rng=np.random.default_rng(87012)
            null=[np.corrcoef(a,rng.permutation(b))[0,1] for _ in range(1000)]
            report[member]=dict(dapi=digest_bytes(raw),shape=im.shape,dy=int(dy),dx=int(dx),positive_contrast=contrast,matched=int(sum(sel)),mean_rank=rho,total_rank=float(spearmanr(v[sel]*area[sel],tot[sel]).statistic),permuted_95=np.percentile(null,[2.5,97.5]).tolist(),gain_vs_shuffle_95=np.percentile(rho-np.array(null),[2.5,97.5]).tolist())
    save_json(folder/'image_audit.json',dict(archive=proof['sha256'],fields=1,table_cells=len(rows),intensity_channels_read=['390 nm blue DAPI'],p21_images_read=0,rounds=report));print(report,flush=True)


def digest_bytes(b):return hashlib.sha256(b).hexdigest()


if __name__=='__main__':audit(Path(sys.argv[1]))
