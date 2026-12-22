"""Verify inference from the portable parameters, labeled queries and each freshly recomputed forest source."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import time
import zipfile
import numpy as np
from threadpoolctl import threadpool_limits


def start(model,query,mapped,archive,stage):
    global MODEL,QUERY,MAPPED,ZIP,STAGE
    MODEL=model;QUERY=query;MAPPED=mapped;STAGE=stage;ZIP=zipfile.ZipFile(archive) if stage=='original' else None


def one(i):
    if STAGE=='original':
        from pancrispr_forest_reader import predict_one
        f=MODEL['features'][i];f=f[f>=0];entry=ZIP.getinfo('ceres-infer/L200_models/model_rd10_'+MODEL['genes'][i]+'.pkl')
        if entry.CRC!=MODEL['archive_crc'][i] or entry.file_size!=MODEL['archive_size'][i]:raise ValueError('Different source tree')
        return predict_one(ZIP.read(entry),MAPPED[:,f]).astype('f4')
    from sanger_refit import fit_one,PARAMS
    return fit_one(MODEL['x'],MODEL['y'][:,i],QUERY,MODEL['features'][i],MODEL['entrez'][i],dict(PARAMS,n_estimators=int(MODEL['trees'][i])))


def run(package,work,stage,archive,workers):
    import importlib.util
    sys.path.insert(0,str(package));spec=importlib.util.spec_from_file_location('portable_sanger_joint',package/'predict.py');api=importlib.util.module_from_spec(spec);spec.loader.exec_module(api)
    from sanger_joint_kernels import quantile_transfer
    work.mkdir(parents=True,exist_ok=True);start_time=time.monotonic()
    with np.load(package/'parameters.npz') as src,(work/'queries.tsv').open() as stream:
        model={k:src[k] for k in src.files};ids,x=api.read_landmarks(stream,model['pilot']);x=np.asfortranarray(x)
    if stage in ('original','modern'):
        mapped=quantile_transfer(model['x'],model['reference'],x) if stage=='original' else None
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork'),initializer=start,initargs=(model,x,mapped,archive,stage)) as pool:
            values=np.stack(list(pool.map(one,range(len(model['genes'])),chunksize=12)),axis=1)
        np.savez_compressed(work/(stage+'.npz'),ids=ids,genes=model['genes'],values=values)
        np.testing.assert_equal(values.shape,(len(x),len(model['genes'])))
        print(json.dumps({'stage':stage,'genes':len(model['genes']),'patients':len(x),'seconds':time.monotonic()-start_time,'workers':workers}),flush=True)
    elif stage=='verify':
        original=np.load(work/'original.npz');modern=np.load(work/'modern.npz');expected=np.load(work/'sealed_forecasts.npz')
        for bank in (original,modern,expected):np.testing.assert_equal(bank['ids'],ids);np.testing.assert_equal(bank['genes'],model['genes'])
        estimate=api.assemble(model,x,np.arange(len(model['genes'])),original['values'],modern['values']);delta=abs(estimate-expected['values']);report={'patients':len(x),'genes':len(model['genes']),'checked':delta.size,'bitwise_equal':int((delta==0).sum()),'max_absolute_error':float(delta.max()),'mean_absolute_error':float(delta.mean())}
        if delta.max()>2e-6:raise ValueError('Fresh model differs: '+str(report))
        (work/'full_replay.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    else:
        chosen=[]
        for b in range(4):
            target=[g for g,v in zip(model['genes'],model['bins']) if v==b];chosen.extend(sorted(target,key=lambda g:hashlib.sha256(g.encode()).digest())[:3])
        with zipfile.ZipFile(archive) as source,zipfile.ZipFile(work/'subset_forests.zip','w',compression=zipfile.ZIP_DEFLATED) as out:
            for gene in chosen:
                member='ceres-infer/L200_models/model_rd10_'+gene+'.pkl';out.writestr(member,source.read(member))
        (work/'subset_targets.json').write_text(json.dumps(chosen)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['original','modern','verify','subset']);p.add_argument('package',type=Path);p.add_argument('work',type=Path);p.add_argument('--archive',type=Path);p.add_argument('--workers',type=int,default=5);a=p.parse_args()
    with threadpool_limits(limits=1):run(a.package,a.work,a.stage,a.archive,a.workers)
