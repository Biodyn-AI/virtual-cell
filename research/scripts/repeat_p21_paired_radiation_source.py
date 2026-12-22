"""Project native paired protein channels at individually specified physical clocks."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.io import loadmat
from repeat_p53_nutlin_source import native_variable, numeric_at
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json, save_npz

PANELS={
    'harvard_wt':('harvard',0,None),
    'darmstadt_wt_24':('darmstadt',24,'Sheng et al Figure 1 and 2 and 3.zip'),
    'darmstadt_wt_20':('darmstadt',20,'Sheng et al Figure 1 and 2 and 3.zip'),
    'darmstadt_pip_24':('darmstadt',24,'Sheng et al Figure 4B-C.zip'),
    'darmstadt_pip_20':('darmstadt',20,'Sheng et al Figure 4B-C.zip'),
}


def select_cells(stream, source_rows, frames):
    """The Harvard table has one row per cell. Never convert unrequested values."""
    wanted=set(source_rows)
    selected=[[float(row[f]) for f in frames] for i,row in enumerate(csv.reader(stream)) if i in wanted]
    if len(selected)!=len(source_rows):raise ValueError('Missing source cell')
    return np.asarray(selected)


def select_hours(stream, frames):
    """Darmstadt stores one clock per row. Stop after the last requested measurement."""
    wanted=set(frames);last=max(frames);rows=[]
    for i,line in enumerate(stream):
        if i in wanted:rows.append(np.fromstring(line,sep=','))
        if i==last:break
    if len(rows)!=len(frames):raise ValueError('Missing camera frame')
    return np.stack(rows,axis=1)


def confirmed_fields(query,known,field):
    """Require matching early values in native optical units to CSV rounding precision."""
    out=[]
    for row in query:
        match=np.flatnonzero(np.isclose(known,row[None,:],rtol=6e-9,atol=6e-7).all(axis=1))
        out.append(str(field[match[0]]) if len(match)==1 else '')
    return np.array(out)


def harvard(root,hours,channels):
    folder=root/'sources_followup/feedforward'
    manifest=json.loads((folder/'sources.json').read_text());sources={Path(f['path']).name:f['sha256'] for f in manifest['files']}
    ann=folder/'annotation.csv'
    if digest(ann)!=sources[ann.name]:raise ValueError('Harvard annotation digest')
    with ann.open(encoding='utf-8-sig') as file:source_ids=np.array([i for i,row in enumerate(csv.reader(file)) if row==["'M20170724_5_5Gy'"]])
    result={}
    for channel in channels:
        f=folder/('traces_Texas.csv' if channel=='p21' else 'traces_CFP.csv')
        if digest(f)!=sources[f.name]:raise ValueError(f.name)
        with f.open(encoding='utf-8-sig') as file:result[channel]=select_cells(file,source_ids,hours*4-1)
    return source_ids,result


def darmstadt(root,member,hours,channels):
    folder=root/'sources_followup/p21';archive=folder/'zsd79s262s.zip'
    manifest=json.loads((folder/'sheng_files.json').read_text())
    published=next(f['content_details']['sha256_hash'] for f in manifest if f['filename']==member)
    with zipfile.ZipFile(archive) as outer:content=outer.read(member)
    if hashlib.sha256(content).hexdigest()!=published:raise ValueError(member)
    result={}
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        clocks=np.loadtxt(z.open('time.csv'),delimiter=',');frames=hours*3
        if np.max(abs(clocks[frames]-hours))>1.e-4:raise ValueError('Hours do not select native acquisition frames')
        for name in channels:
            with io.TextIOWrapper(z.open(name+'.csv')) as f:result[name]=select_hours(f,frames)
    return np.arange(len(next(iter(result.values())))),result


def read(root,g,hours,channels):
    lab,origin,member=PANELS[g]
    if lab=='harvard':return harvard(root,hours,channels)
    return darmstadt(root,member,hours+origin,channels)


def early(folder):
    rows={};root=folder.parent;hours=np.arange(1,17)
    for g,(lab,origin,member) in PANELS.items():
        ids,signals=read(root,g,hours,['p21','p53']);x=signals['p21'];s=signals['p53']
        eligible=np.isfinite(x).all(axis=1)&np.isfinite(s).all(axis=1)
        if lab=='harvard':eligible&=(x!=-1).all(axis=1)&(s!=-1).all(axis=1)
        unique=np.array([f'{g.split("_24")[0].split("_20")[0]}_source{v+1}' for v in ids[eligible]])
        field=np.full(len(unique),g);mapped=np.full(len(unique),'',dtype='<U75')
        if lab=='harvard':
            mat=root/'harvard/MS2_analysis_scripts_20200603/M20170724_dataMatrices_multipleDoses.mat';annotations=loadmat(mat,variable_names=['annotation'],simplify_cells=True)['annotation']
            ix=np.flatnonzero(annotations[:,0]=='M20170724_5_5Gy');i,j=np.broadcast_arrays(ix[:,None],(hours*4-1)[None,:])
            orig=numeric_at(native_variable(mat,'traces_CFP'),(i,j));mapped=confirmed_fields(s[eligible],orig,annotations[ix,1].astype(str))
        out=folder/(g+'_early.npz');save_npz(out,dict(ids=unique,source_row=ids[eligible],field=field,documented_field=mapped,cell=unique,early=x[eligible],upstream=s[eligible],minutes=60*hours))
        rows[g]=dict(source_rows=len(ids),enrolled=int(sum(eligible)),mapped_prior_fields=int(sum(mapped!='')),fields=np.unique(mapped[mapped!='']).tolist(),zeros=[int((v[eligible]==0).sum()) for v in (x,s)],negative_eligible=[int((v[eligible]<0).sum()) for v in (x,s)],packet=digest(out),clock=(origin+hours).tolist(),target_hour=origin+22)
    save_json(folder/'earlier.json',rows)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('folder',type=Path);args=a.parse_args();early(args.folder)
