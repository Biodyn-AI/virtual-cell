"""Independently count screen outcomes from frozen probabilities using only the standard library."""
import argparse
from array import array
import gzip
import heapq
import io
import json
from pathlib import Path
import sys
import zipfile


def count(archive):
    report={}
    with zipfile.ZipFile(archive) as source:
        spec=json.loads(source.read('axes.json'));genes=spec['genes'];freq=spec['frequency'];common=set(spec['shared'])
        for cohort,info in spec['cohorts'].items():
            patients=info['ids'];labels=info['tissue'];measured=set(info['measured']);cells=len(patients)*len(genes)
            truth=source.read(cohort+'/truth');individual=array('d');individual.frombytes(source.read(cohort+'/individual'))
            static=array('d');static.frombytes(source.read(cohort+'/static'))
            if sys.byteorder!='little': individual.byteswap();static.byteswap()
            if not len(truth)==len(individual)==len(static)==cells:raise ValueError('Different raw array lengths')
            for panel in ('full','shared'):
                for cap in (50,25,10):
                    cols=[j for j,g in enumerate(genes) if freq[j]<=cap/100 and (panel=='full' or g in common) and j in measured]
                    key=f'{cohort}_{panel}_{cap}'
                    scores={}
                    for name,values in [('individual',individual),('static',static)]:
                        selections=[]
                        for i in range(len(patients)):
                            row=i*len(genes)
                            selections.append(heapq.nsmallest(100,cols,key=lambda j:(-values[row+j],genes[j])))
                        match=[[sum(truth[i*len(genes)+j] for j in choice) for choice in selections] for i in range(len(patients))]
                        hits=[row[i] for i,row in enumerate(match)];paired=[];swaps=[]
                        for i,tissue in enumerate(labels):
                            peers=[k for k,t in enumerate(labels) if k!=i and t==tissue]
                            if peers:
                                paired.append(hits[i]);swaps.append(sum(match[i][k] for k in peers)/len(peers))
                        scores[name]=dict(hits=hits,matched=sum(paired)/len(paired)/100,swapped=sum(swaps)/len(swaps)/100)
                    report[key]=scores
    return report


def inputs(root,output):
    import numpy as np
    from organoid_nomination_v2_score import cohort,ADHERENT,STUDY
    studies=root/'analyses';folder=studies/STUDY
    with np.load(folder/'eligibility.npz') as z: genes=z['genes'];freq=z['events']/z['observed']
    with np.load(studies/ADHERENT/'shared_forecasts.npz') as z,np.load(studies/'2026-12-05-weke/forecasts.npz') as w:shared=np.intersect1d(z['genes'],w['genes'])
    spec=dict(genes=genes.tolist(),frequency=freq.tolist(),shared=shared.tolist(),cohorts={})
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED) as out:
        for name in ('adherent','dome','sanger'):
            _,_,_,ids,tissue,y,q=cohort(studies,folder,name)
            model='sanger' if name=='sanger' else 'broad'
            spec['cohorts'][name]=dict(ids=ids.tolist(),tissue=tissue.tolist(),measured=np.flatnonzero(np.isfinite(y).all(0)).tolist())
            out.writestr(name+'/truth',(y<-.5).astype('u1').tobytes())
            for k in ('individual','static'):out.writestr(name+'/'+k,q[model+'_'+k].astype('<f8').tobytes())
        out.writestr('axes.json',json.dumps(spec))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=['prepare','count']);cli.add_argument('input');cli.add_argument('--output',type=Path)
    args=cli.parse_args()
    if args.stage=='prepare':inputs(Path(args.input),args.output)
    else:
        payload=io.BytesIO(sys.stdin.buffer.read()) if args.input=='-' else Path(args.input)
        print(json.dumps(count(payload),allow_nan=False))
