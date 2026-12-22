"""Read only the first sixteen post-exposure hours of the additional p21 recordings."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
from scipy.spatial import cKDTree

from repeat_p21_paired_radiation_source import select_hours
from repeat_turnover_external_data import digest
from repeat_turnover_sparse_source import save_json,save_npz


def shape_duplicate(query,references):
    """Compare earlier within-cell shapes up to positive scale and additive background."""
    def normalized(z):
        finite=np.isfinite(z).all(1);spread=np.ptp(z,axis=1)
        keep=finite&(spread>1e-8)
        return (z[keep]-z[keep].min(1)[:,None])/spread[keep,None],np.flatnonzero(keep)
    test,rows=normalized(query);out=np.zeros(len(query),bool)
    for candidate in references:
        known,_=normalized(candidate)
        if not len(test) or not len(known):continue
        # A maximum-coordinate tolerance checks all sixteen optical values.
        nearest,_=cKDTree(known).query(test,p=np.inf,k=1)
        out[rows]|=nearest<=1e-4
    return out


def inspect(root):
    proof={};hist=root/'p21_paired_5gy';stage=root/'p21_probability_new_sources';stage.mkdir(exist_ok=True)
    harmonized={}
    previous={k:[] for k in ('harvard','darmstadt')}
    for group in ('harvard_wt','darmstadt_wt_24','darmstadt_wt_20','darmstadt_pip_24','darmstadt_pip_20'):
        p=hist/(group+'_early.npz')
        expected=json.loads((hist/'earlier.json').read_text())[group]['packet']
        if digest(p)!=expected:raise ValueError('Historical optical reference differs')
        with np.load(p) as b:previous[group.split('_')[0]].append(b['early'])
    source=root/'sources_followup/feedforward';paths={Path(v['path']).name:v['sha256'] for v in json.loads((source/'sources.json').read_text())['files']}
    annotation=source/'annotation.csv';signal=source/'traces_Texas.csv'
    if digest(annotation)!=paths[annotation.name] or digest(signal)!=paths[signal.name]:raise ValueError('Different Harvard deposition')
    with annotation.open(encoding='utf-8-sig') as f:labels=[x[0] for x in csv.reader(f)]
    doses={'harvard_2p5':("'M20170724_6_2point5Gy'",2.5),'harvard_10':("'M20170724_4_10Gy'",10.)}
    for group,(label,dose) in doses.items():
        ids=np.flatnonzero(np.asarray(labels)==label);keep=set(ids);rows=[]
        with signal.open('rb') as raw:
            for i,line in enumerate(raw):
                if i in keep:
                    prefix=line.split(b',',64)[:64]
                    rows.append([float(prefix[f]) for f in range(3,64,4)])
        harmonized[group]=(ids,np.asarray(rows),'harvard',dose,paths[signal.name])
    source=root/'sources_followup/p21';archive=source/'zsd79s262s.zip';name='Sheng et al Figure 3K.zip'
    expected=next(v['content_details']['sha256_hash'] for v in json.loads((source/'sheng_files.json').read_text()) if v['filename']==name)
    with zipfile.ZipFile(archive) as outer:content=outer.read(name)
    if hashlib.sha256(content).hexdigest()!=expected:raise ValueError('Different Fig 3K data')
    with zipfile.ZipFile(io.BytesIO(content)) as inner:
        clocks=np.loadtxt(inner.open('time.csv'),delimiter=',');frames=np.arange(1,17)*3
        if np.max(abs(clocks[frames]-np.arange(1,17)))>1e-4:raise ValueError('Unverified receiving clock')
        for group,file in [('darmstadt_wt','p21_p21wt.csv'),('darmstadt_pip','p21_p21PIPmut.csv')]:
            with io.TextIOWrapper(inner.open(file)) as f:early=select_hours(f,frames)
            harmonized[group]=(np.arange(len(early)),early,'darmstadt',5.,expected)
    for group,(rows,early,site,dose,native) in harmonized.items():
        valid=np.isfinite(early).all(1)
        if site=='harvard':valid&=(early!=-1).all(1)
        selected=early[valid];row=rows[valid]
        prior=shape_duplicate(selected,previous[site])
        other=[x[1] for n,x in harmonized.items() if n!=group and x[2]==site]
        cross=shape_duplicate(selected,other)
        packet=stage/(group+'_early.npz')
        save_npz(packet,dict(ids=np.array([group+'_row'+str(i+1) for i in row]),source_rows=row,early=selected,
                 matches_prior_early_shape=prior,matches_other_condition_early_shape=cross,hours=np.arange(1,17)))
        proof[group]=dict(source=native,packet=digest(packet),rows=len(rows),eligible=len(selected),dose_gy=dose,
               matches_prior_early_shape=int(prior.sum()),matches_other_condition_early_shape=int(cross.sum()),
               constant_early=int(np.sum(np.ptp(selected,axis=1)==0)),identified_field_totals_available=False,
               target_hour=22,post_issue_p21_measurements_decoded=0)
    save_json(stage/'source_qualification.json',dict(groups=proof,reader=digest(Path(__file__))))


if __name__=='__main__':inspect(Path(sys.argv[1]).resolve())
