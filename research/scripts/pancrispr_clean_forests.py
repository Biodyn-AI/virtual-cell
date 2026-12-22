"""Reevaluate the original forests on every historical and receiving landmark vector of the clean study."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import time
import zipfile

import numpy as np
from threadpoolctl import threadpool_limits

from pancrispr_clean_refit import impute
from pancrispr_forest_reader import predict_one
from pancrispr_independent_refit import hash_file


def open_archive(path):
    global ZIP
    ZIP=zipfile.ZipFile(path)


def run_gene(i):
    idx=FEATURES[i];idx=idx[idx>=0]
    raw=ZIP.read('ceres-infer/L200_models/model_rd10_'+SYMS[i]+'.pkl')
    return i,predict_one(raw,QUERIES[:,idx]).astype('f4')


def run(root,study,workers):
    global QUERIES,FEATURES,SYMS
    a=study/'clean_refit';old=root/'source-archives'/'2026-12-05-pancrispr-landmark';archive=old/'ceres-infer.zip'
    release=json.loads((old/'full_archive_receipt.json').read_text())
    if release['md5']!='3811e49729e22d3146d2d57c04f0834c' or archive.stat().st_size!=release['bytes']:raise ValueError('Different original archive')
    parts=[];labels=[];size=[];start=time.monotonic()
    with np.load(a/'development.npz') as u,np.load(a/'native_bridges.npz') as br:
        geo=u['genes'];SYMS=u['symbols'];FEATURES=u['features'];x=u['x'];non=u['noncontrol']
        for tag in ('control','query'):
            xx=x[non] if tag=='control' else x;bridge='control' if tag=='control' else 'full'
            with np.load(a/(tag+'_calibration.npz')) as q:
                for kind,values in [('historic',impute(xx,xx)),('raw',q['raw']),('adjusted',q['adjusted'])]:
                    for scale,val in [('authored',values),('authored_native_units',br[bridge+'_target']+br[bridge+'_slope']*(values-br[bridge+'_source']))]:
                        parts.append(val.astype('f4'));labels.append(tag+'_'+kind+'_'+scale);size.append(len(val))
    QUERIES=np.vstack(parts);pred=np.empty((len(QUERIES),len(geo)),dtype='f4')
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork'),initializer=open_archive,initargs=(archive,)) as pool:
        for i,col in pool.map(run_gene,range(len(geo)),chunksize=12):
            pred[:,i]=col
            if (i+1)%2048==0:print(i+1,round(time.monotonic()-start),flush=True)
    offsets=np.r_[0,np.cumsum(size)];packed={label:pred[offsets[i]:offsets[i+1]] for i,label in enumerate(labels)}
    out=a/'authored_forecasts.npz';np.savez_compressed(out,genes=geo,**packed)
    (a/'authored_receipt.json').write_text(json.dumps(dict(output_sha256=hash_file(out),publisher_md5=release['md5'],genes=len(geo),rows=len(QUERIES),seconds=time.monotonic()-start))+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('study',type=Path);p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    with threadpool_limits(1):run(args.root,args.study,args.workers)
