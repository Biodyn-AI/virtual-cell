"""Re-read both physical antibody channels after the F87 predictions are protected."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
from PIL import Image
from scipy.stats import spearmanr
from repeat_p21_cross_sectional_score import inspect_site
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def resolve(cal_p53,cal_p21,channels):
    options={}
    for target,up in [('green','far_red'),('far_red','green')]:
        p=float(spearmanr(cal_p53,channels[up]).statistic);q=float(spearmanr(cal_p21,channels[target]).statistic)
        options[target]=dict(p53_channel=up,p53_correlation=p,p21_correlation=q,sum=p+q)
    best=max(options,key=lambda k:options[k]['sum']);runner=next(k for k in options if k!=best);v=options[best]
    return options,(best if min(v['p21_correlation'],v['p53_correlation'])>.70 and v['sum']-options[runner]['sum']>.25 else None)


def measure(folder):
    issue=folder/'issue_manifest.json';recovery=json.loads((folder/'issue_restore.json').read_text())
    if digest(issue)!=recovery['issue_manifest']:raise ValueError('Unsigned issue')
    expected=json.loads((folder/'pixel_source_restore.json').read_text())
    if digest(folder/'pixel_registration.md')!=expected['registration'] or digest(folder/'image_audit.json')!=expected['audit']:raise ValueError('Changed optical registration')
    src=folder.parent/'sources_followup/barr_model/optical_sources';images=src/'zurich_4i_images.zip';audit=json.loads((folder/'image_audit.json').read_text())
    if digest(images)!=audit['archive']:raise ValueError('Different source field')
    rel,geometry=next((k,v) for k,v in audit['rounds'].items() if '/p53-p21/' in k)
    with (src/'zurich_analysis_parameters_iterative_staining.txt').open(newline='') as stream:
        r=csv.DictReader(stream,delimiter='\t');r.fieldnames=[s.strip() for s in r.fieldnames]
        coords={row['Object ID'].strip():(float(row['Center Y'])+geometry['dy'],float(row['Center X'])+geometry['dx'],.5*np.sqrt(float(row['Area'])/np.pi)) for row in r}
    with np.load(folder/'zurich_packet.npz') as b:ids=b['ids'];train=b['train_ids'];cal_p21=b['native']
    with np.load(folder/'zurich_roster.npz') as b:
        lookup=dict(zip(b['ids'],b['raw'][:,0],strict=True));cal_p53=np.array([lookup[i] for i in train])
    all_ids=np.r_[train,ids];values={};channels={}
    with zipfile.ZipFile(images) as archive:
        for channel,wavelength in [('green','473'),('far_red','631')]:
            member=next(k for k in archive.namelist() if '/p53-p21/' in k and f'wv {wavelength} ' in k);raw=archive.read(member);im=np.array(Image.open(io.BytesIO(raw)));read=[]
            for key in all_ids:
                cy,cx,rr=coords[key];lx,hx=int(cx-rr),int(cx+rr)+1;ly,hy=int(cy-rr),int(cy+rr)+1;yy,xx=np.ogrid[ly:hy,lx:hx];mask=(xx-cx)**2+(yy-cy)**2<=rr*rr
                if lx<0 or ly<0 or hx>im.shape[1] or hy>im.shape[0]:raise ValueError('Registered core outside actual field')
                sample=im[ly:hy,lx:hx][mask];read.append((sample.mean(),np.median(sample)))
            values[channel]=np.array(read);channels[channel]=dict(file=member,sha256=hashlib.sha256(raw).hexdigest())
    options,accepted=resolve(cal_p53,cal_p21,{k:v[:len(train),0] for k,v in values.items()});outcomes={}
    for channel in ([accepted] if accepted else values):
        for j,functional in enumerate(('mean','median')):
            label=channel+'_'+functional;v=values[channel][len(train):,j];p=folder/('zurich_pixel_'+label+'_outcomes.npz');save_npz(p,dict(ids=ids,target=v,observed=np.isfinite(v)));outcomes[label]=digest(p)
    save_json(folder/'pixel_readout.json',dict(issue=digest(issue),registration=digest(folder/'pixel_registration.md'),labels=options,accepted_p21=accepted,calibration_rows=len(train),held_rows=len(ids),channels=channels,outcomes=outcomes))


def score(folder):
    raw=json.loads((folder/'pixel_readout.json').read_text());summary={}
    with np.load(folder/'zurich_outcomes.npz') as x:ids=x['ids'];target=x['target']
    for label,check in raw['outcomes'].items():
        p=folder/('zurich_pixel_'+label+'_outcomes.npz')
        if digest(p)!=check:raise ValueError(label)
        with np.load(p) as x:np.testing.assert_equal(ids,x['ids']);v=x['target'];selected=np.isfinite(target)&np.isfinite(v)
        one=inspect_site(folder,'zurich',endpoint=p);one['published_table_correlation']=float(spearmanr(target[selected],v[selected]).statistic);summary[label]=one
    save_json(folder/'pixel_results.json',dict(readout=digest(folder/'pixel_readout.json'),groups=summary))


if __name__=='__main__':
    a=sys.argv[1:];(measure if a[0]=='measure' else score)(Path(a[1]))
