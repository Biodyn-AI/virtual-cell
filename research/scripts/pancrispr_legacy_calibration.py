"""Translate modern pilot features into native CERES units using matched historical patients."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.request

import numpy as np
import pandas as pd
from organoid_assay_bridge import fit_bridge, project
from organoid_fitness_score import patient_means
from organoid_trplet import digest
from pancrispr_landmark_data import gene_ids,STUDY,META


def acquire(folder):
    desc=folder/'19q4_release.json'
    if not desc.exists():
        with urllib.request.urlopen('https://api.figshare.com/v2/articles/11384241/versions/3',timeout=30) as resp:desc.write_bytes(resp.read())
    rec=next(x for x in json.loads(desc.read_text())['files'] if x['name']=='Achilles_gene_effect.csv');dest=folder/'19q4_Achilles_gene_effect.csv'
    if dest.exists():return dest
    part=folder/'19q4-ranges';part.mkdir(exist_ok=True);size=rec['size'];block=4*1024**2
    def fetch(first):
        last=min(size,first+block)-1;p=part/str(first)
        if p.exists() and p.stat().st_size==last-first+1:return p
        for attempt in range(5):
            try:
                request=urllib.request.Request(rec['download_url']+f'?chunk={first}-{last}',headers={'Range':f'bytes={first}-{last}'})
                with urllib.request.urlopen(request,timeout=45) as reply:
                    if reply.status!=206 or reply.headers.get('Content-Range')!=f'bytes {first}-{last}/{size}':raise ValueError('Public range mismatch')
                    buf=reply.read()
                if len(buf)!=last-first+1:raise ValueError('Partial CERES input')
                p.write_bytes(buf);return p
            except (OSError,ValueError):
                if attempt==4:raise
                time.sleep(2**attempt)
    with ThreadPoolExecutor(max_workers=4) as pool:blocks=list(pool.map(fetch,range(0,size,block)))
    h=hashlib.md5();tmp=dest.with_suffix('.partial')
    with tmp.open('wb') as stream:
        for p in blocks:buf=p.read_bytes();stream.write(buf);h.update(buf)
    if h.hexdigest()!=rec['computed_md5']:raise ValueError('19Q4 publisher checksum mismatch')
    tmp.replace(dest);return dest


def fit(root):
    study=root/'analyses'/STUDY;src=root/'source-archives'/STUDY;old=acquire(src);modern=root/'source-archives/organoid-fitness-published/depmap24q4/CRISPRGeneEffect.csv'
    with np.load(study/'inputs.npz') as q, np.load(study/'history.npz') as h:
        ids=q['pilot'];lines=h['lines'];incoming=np.vstack([q['train_pilot'],q['test_pilot']])
    def load_pilots(path):
        h=pd.read_csv(path,nrows=0).columns; mapping=dict(zip(gene_ids(h[1:]),h[1:]))
        return pd.read_csv(path,usecols=[h[0],*[mapping[i] for i in ids]],index_col=h[0])[[mapping[i] for i in ids]]
    a=load_pilots(modern);b=load_pilots(old);common=a.index.intersection(b.index).intersection(lines)
    patients=pd.DataFrame(json.loads((root/'source-archives'/META/'depmap_model_metadata.json').read_text())).loc[common].PatientID.to_numpy();units=np.unique(patients)
    x=patient_means(a.loc[common].to_numpy(),patients,units);y=patient_means(b.loc[common].to_numpy(),patients,units)
    # Use the same complete historical patient pairs at every landmark.
    complete=np.isfinite(x).all(1)&np.isfinite(y).all(1);m=fit_bridge(x[complete],y[complete]);dest=study/'native_pilot.npz'
    np.savez_compressed(dest,pilot=ids,patients=units[complete],converted=project(incoming,m).astype('f4'),**m)
    (study/'native_pilot.json').write_text(json.dumps(dict(old_sha256=digest(old),modern_sha256=digest(modern),models=len(common),patients=int(complete.sum()),converted_sha256=digest(dest),pooled_slope=float(m['common'])),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);fit(p.parse_args().root)
