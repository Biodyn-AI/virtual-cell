"""Recalculate every assay-condition MAE directly from the released source CSVs and frozen arrays."""
import argparse
import csv
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np


def audit(stream):
    with zipfile.ZipFile(stream) as archive:
        def read(name):return archive.read(name)
        measurements={}
        for path in archive.namelist():
            if path.endswith('.csv'):
                rows=list(csv.DictReader(io.StringIO(read(path).decode())))
                for name in rows[0]:
                    if name!='gene':measurements[(path,name)]={r['gene']:float(r[name]) if r[name] not in ('','NA','NaN') else float('nan') for r in rows}
        first=json.loads(read('condition-report.json'));second=json.loads(read('clone-report.json'));errors=[];condition_count=0;clone_count=0
        with np.load(io.BytesIO(read('condition.npz'))) as pred:
            genes=pred['genes'];names=pred['methods'];cube=pred['scores']
            for i,label in enumerate(pred['conditions']):
                study=first['conditions'][label];sources=[s for (path,col),s in measurements.items() if col==label]
                if len(sources)!=1:raise ValueError('Ambiguous native reference '+label)
                truth=np.array([sources[0].get(g,np.nan) for g in genes]);finite=np.isfinite(truth)
                if finite.sum()!=study['genes']:raise ValueError('Different native target counts')
                for j,name in enumerate(names):
                    mae=np.mean(np.abs(cube[i,j,finite].astype(float)-truth[finite]));errors.append(abs(mae-study['methods'][name]['mae']));condition_count+=1
        with np.load(io.BytesIO(read('clone.npz'))) as pred:
            genes=pred['genes'];rows=pred['rows'];values=pred['predictions']
            for label,study in second['comparisons'].items():
                budget,filename,cond=label.split('/');col='HT-29_'+('KYD21' if cond=='KY21' else 'AvanaD'+cond[-2:])+'_Sanger_BroadSource'
                truth=np.array([measurements[(filename,col)].get(g,np.nan) for g in genes]);finite=np.isfinite(truth)
                if finite.sum()!=study['n']:raise ValueError('Different clone target counts')
                for i,(b,c,name) in enumerate(rows):
                    if b==budget and c==cond:
                        mae=np.mean(np.abs(values[i,finite].astype(float)-truth[finite]));errors.append(abs(mae-study['methods'][name]['mae']));clone_count+=1
    if max(errors)>2e-10:raise ValueError('Independent MAE differs')
    return dict(condition_maes=condition_count,clone_maes=clone_count,maximum_absolute_difference=float(max(errors)))


def package(root,output):
    source=root/'source-archives/2026-12-05-fitness-condition-transfer'
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as archive:
        for path in sorted(source.glob('Alternate*GeneScore*.csv')):archive.write(path,path.name)
        for name in ('clone','condition'):
            study=root/'analyses'/('2026-12-05-fitness-'+name+'-transfer')
            archive.write(study/'forecasts.npz',name+'.npz');archive.write(study/'scores.json',name+'-report.json')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True);a=sub.add_parser('package');a.add_argument('root',type=Path);a.add_argument('output',type=Path);sub.add_parser('verify');opts=p.parse_args()
    if opts.mode=='package':package(opts.root,opts.output)
    else:print(json.dumps(audit(io.BytesIO(sys.stdin.buffer.read())),indent=2))
