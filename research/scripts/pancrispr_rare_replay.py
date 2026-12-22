"""Reproduce the selected probability head from portable parameters using the standard library."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys


def dot(left,right):
    return math.fsum(a*b for a,b in zip(left,right))


def recount(inputs):
    model=inputs['source']
    max_error=0.
    checked=0
    for row in inputs['queries']:
        lab=inputs['libraries'][row['library']]
        q=row['pilot']
        z=[max(-6,min(6,(v-h-m)/s))-u for v,h,m,s,u in zip(q,lab['input_shift'],model['xmean'],model['xsd'],model['zmean'])]
        local_x=[max(-6,min(6,(v-m)/s)) for v,m,s in zip(q,lab['xmean'],model['xsd'])]
        kernel=[dot(local_x,support)/len(local_x) for support in lab['local_z']]
        for j,golden in enumerate(row['expected']):
            prob=model['frequency'][j]
            coef=model['logistic']
            deviation=-dot(z,model['continuous'][j])/model['sd'][j]
            lift=dot(z,model['event'][j])/max(math.sqrt(prob*(1-prob)),.05)
            prior=min(1-.0001,max(.0001,lab['prior'][j]))
            logit=math.log(prior/(1-prior))+coef[2]*deviation+coef[3]*lift
            score=1/(1+math.exp(-max(-35,min(35,logit))))+dot(kernel,lab['correction'][j])
            max_error=max(max_error,abs(min(1-1e-5,max(1e-5,score))-golden))
            checked+=1
    return dict(patients=len(inputs['queries']),genes=len(model['sd']),probabilities=checked,max_absolute_error=max_error)


def prepare(root,dest):
    import numpy as np
    import pandas as pd
    from pancrispr_rare_head import STUDY,PRIMARY,SECOND
    study=root/'analyses'/STUDY
    with np.load(study/'historical.npz') as b:
        genes=b['genes']
        subset=sorted(range(len(genes)),key=lambda i:hashlib.sha256(('rare-replay-v1/'+genes[i]).encode()).digest())[:80]
        source={k:b[k].tolist() for k in ('xmean','xsd','zmean','logistic')}
        for k in ('continuous','event'):
            source[k]=b[k][:,subset].T.tolist()
        for k in ('sd','frequency'):
            source[k]=b[k][subset].tolist()
        median=b['xmedian']
    libs={}
    for lib in ('Avana','Humagne-CD'):
        with np.load(study/('library_'+lib+'.npz')) as b:
            libs[lib]={k:b[k].tolist() for k in ('input_shift','xmean','local_z')}
            libs[lib]['prior']=b['prior'][subset].tolist()
            libs[lib]['correction']=b['correction'][:,subset].T.tolist()
    queries=[]
    third='2026-12-05-pancrispr-reserve'
    for cohort,tag in [(PRIMARY,'primary'),(SECOND,'second'),(third,third)]:
        folder=root/'analyses'/cohort
        with np.load(folder/'inputs.npz') as q,np.load(study/(tag+'.npz')) as seal:
            np.testing.assert_array_equal(q['ids'],seal['ids'])
            if 'fitness' in q:
                matrix=q['fitness']
            else:
                matrix=np.where(q['measured_pilot'],q['test_pilot'],np.nan)
            levels=pd.read_csv(folder/'roster.csv').set_index('ScreenID').loc[q['ids']].Library.to_numpy(str)
            preds=seal['probability'][list(seal['methods']).index('local_kernel')]
            for i,lib in enumerate(levels):
                x=np.where(np.isfinite(matrix[i]),matrix[i],median+libs[lib]['input_shift'])
                queries.append(dict(library=lib,pilot=x.tolist(),expected=preds[i,subset].tolist()))
    packed=dict(source=source,libraries=libs,queries=queries,genes=genes[subset].tolist())
    dest.write_bytes(gzip.compress(json.dumps(packed,separators=(',',':'),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest='stage',required=True)
    p=cmd.add_parser('prepare')
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    cmd.add_parser('recount')
    args=parser.parse_args()
    if args.stage=='prepare':
        prepare(args.root,args.dest)
    else:
        print(json.dumps(recount(json.loads(gzip.decompress(sys.stdin.buffer.read())))))
