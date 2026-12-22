"""Evaluate the released L200 forest nodes and verify the authors' three example profiles."""
import argparse
import csv
import io
import json
from pathlib import Path
import re
import time
import zipfile

import numpy as np
import pandas as pd
from pancrispr_forest_reader import ForestReader, forest_predictions, predict_one
from organoid_trplet import digest
from pancrispr_goloco_source import BLOCK

STUDY='2026-12-05-pancrispr-landmark'


def run(root,limit=None,native_units=False,extra_query=None,output_dir=None):
    archive=root/'source-archives'/STUDY;study=root/'analyses'/STUDY;demo=pd.read_csv(archive/'PC9SKMELCOLO_L200_CERES_Features.csv')
    gold=pd.read_csv(archive/'PC9SKMELCOLO_L200_CERES_Features_prediction.csv').set_index('gene');dose=demo.feature.tolist()
    ids=[re.search(r'\((\d+)\)',n)[1] for n in dose];example=demo.drop(columns='feature').to_numpy(float).T
    with np.load(study/'inputs.npz') as b:
        pilot=list(b['pilot']);query=np.vstack([b['train_pilot'],b['test_pilot']]);symbols=b['symbols'];genes=b['targets']
    if extra_query is not None:
        with np.load(extra_query) as ext:
            if not np.array_equal(ext['pilot'],pilot):raise ValueError('Additional pilot gene order differs')
            query=ext['test_pilot']
    if native_units:
        source=study/'native_pilot.npz'
        if digest(source)!=json.loads((study/'native_pilot.json').read_text())['converted_sha256']:raise ValueError('CERES calibration changed')
        with np.load(source) as conv:
            if extra_query is None:query=conv['converted']
            else:query=conv['target']+conv['slope']*(query-conv['source'])
    public_file=archive/'ceres-infer.zip';public_file=public_file if public_file.exists() else archive/'directory-only.partial'; examples=[];forecast=[];outgenes=[];features=[];rejected={};all_example_errors=[]
    with zipfile.ZipFile(public_file) as z:
        members=set(z.namelist());prefix='ceres-infer/L200_models/'
        for symbol,gene in zip(symbols,genes):
            fr=prefix+'model_rd10_'+symbol+'.pkl';ff=prefix+'feats_'+symbol+'.csv'
            if fr not in members or ff not in members or symbol not in gold.index:continue
            if not (archive/'l200_ready.json').is_file():
                entry=z.getinfo(fr); start=entry.header_offset//BLOCK*BLOCK
                end=(entry.header_offset+entry.compress_size+256)//BLOCK*BLOCK
                # ZIP local-header length varies. Require verified blocks through the payload.
                for offset in range(start,end+1,BLOCK):
                    receipt=archive/'checked-ranges'/(str(offset)+'.json')
                    for attempt in range(600):
                        if receipt.exists() or (archive/'l200_ready.json').exists():break
                        time.sleep(2)
                    else:raise TimeoutError('No verified public model range '+str(offset))
            feat={row['feature'] for row in list(csv.DictReader(io.StringIO(z.read(ff).decode())))[:10]}
            # The released app applies an isin filter to the submitted frame, retaining
            # its original row order. The illustrated input fixes this ordering.
            mask=[i for i,name in enumerate(dose) if name in feat]
            if not all(ids[i] in pilot for i in mask) or len(mask)!=len(feat):continue
            lookup=[pilot.index(ids[i]) for i in mask];full=np.vstack([example[:,mask],query[:,lookup]]);pred=predict_one(z.read(fr),full)
            truth=gold.loc[symbol,[c+' (CERES Pred)' for c in demo.columns[1:]]].to_numpy(dtype=float);error=float(np.max(abs(pred[:3]-truth)));all_example_errors.append(error)
            if error>2e-6:
                rejected[symbol]=error;continue
            examples.append(error);outgenes.append(gene);features.append(lookup);forecast.append(pred[3:].astype('f4'))
            if len(examples)%1000==0:print('Verified targets',len(examples),flush=True)
            if limit and len(examples)>=limit:break
    if not examples:raise ValueError('No published example reproduced')
    if limit:
        print('Sampling check',len(examples),max(examples),rejected);return
    dest_folder=output_dir or study;dest_folder.mkdir(parents=True,exist_ok=True)
    stem='authored_native_units' if native_units else 'authored'
    dest=dest_folder/(stem+'.npz');width=max(map(len,features));idx=np.full((len(features),width),-1,dtype='i2')
    for i,indices in enumerate(features):idx[i,:len(indices)]=indices
    np.savez_compressed(dest,genes=np.array(outgenes),predictions=np.stack(forecast,axis=1),pilot_indices=idx)
    (dest_folder/(stem+'.json')).write_text(json.dumps(dict(targets=len(examples),examples=3,max_verified_error=max(examples),largest_checked_error=max(all_example_errors),
        rejected_sentinel=rejected,source_checksum='md5:3811e49729e22d3146d2d57c04f0834c',input_sha256=digest(extra_query or study/'inputs.npz'),native_units=native_units,forecast_sha256=digest(dest)),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--limit',type=int);p.add_argument('--native-units',action='store_true');p.add_argument('--extra-query',type=Path);p.add_argument('--output-dir',type=Path);a=p.parse_args();run(a.root,a.limit,a.native_units,a.extra_query,a.output_dir)
