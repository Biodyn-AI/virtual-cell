"""Reapply the authors' TrPLet recipes to new RNA and independently verify historical replay."""
import argparse
import io
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np

from organoid_trplet import digest,seal,train
from organoid_trplet_score import axis_map


def make_queries(source,new):
    genes=np.array(new['genes'],dtype=str);ids=np.array(new['ids'],dtype=str)
    tpm=np.asarray(new['tpm'])
    if len(set(ids))!=len(ids) or set(ids)&set(source['query_ids']):
        raise ValueError('New organoid identifiers must be unique and separate from replay queries')
    if tpm.shape!=(len(ids),len(genes)) or not np.isfinite(tpm).all() or np.any(tpm<0):
        raise ValueError('Nonnegative finite unlogged TPM must cover the named sample and gene axes')
    x=np.log2(1+tpm[:,axis_map(genes,source['features'])].astype(float)).astype('f4').astype(float)
    # Historical Broad and Sanger controls validate query harmonization and full estimator replay.
    old=source['q'];iq=np.array([0,len(old)-1])
    return np.r_[ids,source['query_ids'][iq]],np.vstack([x,old[iq]])


def prepare(historical,query,out):
    original=historical/'train.npz';expected=json.loads((historical/'coverage.json').read_text())
    if digest(original)!=expected['train_sha256']:raise ValueError('Historical source changed')
    file=out/'train_for_new_queries.npz';record=out/'query_seal.json'
    query_hash=digest(query)
    if record.exists():
        previous=json.loads(record.read_text())
        if (previous['source_sha256'],previous['query_sha256'],previous['training_sha256'])!=(expected['train_sha256'],query_hash,digest(file)):
            raise ValueError('A changed RNA or training source requires a fresh checkpoint folder')
        return
    with np.load(original) as b,np.load(query) as q:
        ids,x=make_queries(b,q);n=len(q['ids'])
        overlaps=sorted(set(q['ids'])&set(b['lines']))
        features=len(b['features'])
    out.mkdir(exist_ok=True,parents=True)
    tmp=file.with_suffix('.partial')
    # Copy each source array's original NPY payload unchanged. Replace the two query members only.
    with zipfile.ZipFile(original) as source,zipfile.ZipFile(tmp,'w') as destination:
        for member in source.namelist():
            if member in ['q.npy','query_ids.npy']:continue
            with source.open(member) as a,destination.open(member,'w') as b:
                shutil.copyfileobj(a,b)
        for key,v in [('q.npy',x),('query_ids.npy',ids)]:
            buf=io.BytesIO();np.save(buf,v,allow_pickle=False);destination.writestr(key,buf.getvalue())
    with zipfile.ZipFile(original) as a,zipfile.ZipFile(tmp) as b:
        preserved={m.filename:[m.CRC,m.file_size] for m in a.infolist() if m.filename not in ('q.npy','query_ids.npy')}
        if any([b.getinfo(n).CRC,b.getinfo(n).file_size]!=values for n,values in preserved.items()):
            raise ValueError('A historical training array changed')
    tmp.replace(file)
    receipt=dict(source_sha256=expected['train_sha256'],training_sha256=digest(file),query_sha256=query_hash,unchanged_source_arrays=preserved,
                 query_ids=ids[:n].tolist(),control_ids=ids[n:].tolist(),features=features,
                 named_source_line_overlap=overlaps)
    record.write_text(json.dumps(receipt,indent=2)+'\n')


def run(historical,out,variant):
    native=out/variant;chunks=native/'chunks';source=out/'train_for_new_queries.npz'
    q=json.loads((out/'query_seal.json').read_text())
    if digest(source)!=q['training_sha256']:raise ValueError('New expression or historical training archive changed')
    for section in ['panel','genome']:
        train(source,chunks,section,variant=variant)
    seal(source,chunks,native,'all',variant)
    prior=historical if variant=='canonical' else historical/'scrubbed'
    previous=json.loads((prior/'all_seal.json').read_text())
    if digest(prior/'all_predictions.npz')!=previous['sha256']:raise ValueError('Historical forecast mismatch')
    with np.load(native/'all_predictions.npz') as new,np.load(prior/'all_predictions.npz') as old:
        if not np.array_equal(old['genes'],new['genes']):raise ValueError('Historical gene axis changed')
        if list(new['ids'])!=q['query_ids']+q['control_ids']:raise ValueError('Different receiving cohort')
        m=len(q['query_ids']);expected=old['p'][axis_map(old['ids'],q['control_ids'])]
        error=float(abs(new['p'][m:]-expected).max())
        np.testing.assert_allclose(new['p'][m:],expected,rtol=0,atol=2e-6)
        payload={k:new[k] for k in ('genes','estimator','group')}
        payload.update(ids=new['ids'][:m],p=new['p'][:m])
        dest=native/'new_organoid_predictions.npz'
        np.savez_compressed(dest,**payload)
    info=dict(file=dest.name,variant=variant,forecast_sha256=digest(dest),source_sha256=q['source_sha256'],
              query_sha256=q['query_sha256'],original_forecast_sha256=previous['sha256'],
              samples=m,genes=len(payload['genes']),historical_replay_max_error=error,
              control_ids=q['control_ids'],named_source_line_overlap=q['named_source_line_overlap'])
    (native/'new_organoid_seal.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=['prepare','canonical','scrubbed'])
    a.add_argument('historical',type=Path);a.add_argument('output',type=Path)
    a.add_argument('--query',type=Path)
    args=a.parse_args()
    if args.stage=='prepare':
        if not args.query:a.error('prepare requires an RNA query')
        prepare(args.historical,args.query,args.output)
    else:run(args.historical,args.output,args.stage)
