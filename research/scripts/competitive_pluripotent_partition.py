"""Freeze one target split shared by independent assays and physically separate the receiving outcomes."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def partition(targets):
    if len(set(targets))!=300 or len(targets)!=300:raise ValueError('Expected the locked 300 distinct H1 targets')
    ordered=sorted(targets,key=lambda target:sha256(('pluripotent-split-01/'+target).encode()).digest())
    return dict(development=sorted(ordered[:180]),validation=sorted(ordered[180:240]),test=sorted(ordered[240:]))


def write_split(source,manifest,output,site):
    groups=json.loads(manifest.read_bytes())['splits']
    with np.load(source,allow_pickle=False) as f:
        targets=f['targets']; genes=f['genes']; effect=f['effect']
        if groups!=partition(targets.tolist()):raise ValueError('Locked target roster changed')
        for label,subset in groups.items():
            values=effect.copy(); values[~np.isin(targets,subset)]=np.nan
            dest=output/label;dest.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(dest/(site+'.npz'),effect=values,genes=genes,targets=targets,
                                split=np.asarray(label),axes_sha256=f['axes_sha256'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest='mode',required=True)
    make=subs.add_parser('register');make.add_argument('axes',type=Path);make.add_argument('manifest',type=Path)
    split=subs.add_parser('split')
    for k in ('source','manifest','output'):split.add_argument(k,type=Path)
    split.add_argument('site')
    a=p.parse_args()
    if a.mode=='register':
        axes=json.loads(gzip.decompress(a.axes.read_bytes()))
        body=dict(axes_sha256=sha256(a.axes.read_bytes()).hexdigest(),splits=partition(axes['targets']))
        a.manifest.write_text(json.dumps(body,sort_keys=True,indent=2,allow_nan=False)+'\n')
    else:write_split(a.source,a.manifest,a.output,a.site)
