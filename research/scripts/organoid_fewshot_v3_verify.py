"""Independently replay raw four-screen predictions on selected donor/block pairs."""
import argparse
from array import array
import io
import json
from pathlib import Path
import struct
import sys
import zipfile


def verify(stream):
    with zipfile.ZipFile(stream) as archive:
        spec=json.loads(archive.read('axes.json'));out={}
        for cohort,groups in spec.items():
            yy=array('d');yy.frombytes(archive.read(cohort+'/truth'))
            if sys.byteorder!='little':yy.byteswap()
            for k,entry in groups.items():
                values=array('f');values.frombytes(archive.read(cohort+'/'+k))
                if sys.byteorder!='little':values.byteswap()
                g=entry['genes']; scores=[]
                for block,donor in entry['pairs']:
                    j=len(scores)*g; start=donor*g
                    scores.append(sum(abs(yy[start+i]-values[j+i]) for i in range(g))/g)
                out[cohort+'/'+k]=scores
        return out


def prepare(root,dest):
    from organoid_fewshot_v3_score import extract,STUDY
    import numpy as np
    import gzip
    study=root/'analyses'/STUDY;report=json.load(gzip.open(study/'scores.json.gz','rt'));spec={};expected={}
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED) as out:
        for cohort in ('adherent','dome','sanger'):
            y,good,_,genes,ids,_,blocks,estimates=extract(root,cohort);key=cohort+'_large';r=report[key]
            methods={'four_empirical_bayes','four_empirical_bayes_static','four_mean',r['strict']['best']};spec[cohort]={}
            out.writestr(cohort+'/truth',y[:,good].astype('<f8').tobytes())
            # Three predetermined donors and three calibration blocks span each axis.
            indices=[(int(i),int(j)) for i in np.linspace(0,len(blocks)-1,3,dtype=int) for j in np.linspace(0,len(ids)-1,3,dtype=int)]
            with np.load(study/'mae_by_donor_and_group.npz') as b:losses=dict(zip(b[key+'_methods'],b[key+'_losses']))
            for name,p in estimates():
                if name in methods:
                    spec[cohort][name]=dict(genes=int(good.sum()),pairs=indices)
                    out.writestr(cohort+'/'+name,np.array([p[i,j,good] for i,j in indices],dtype='<f4').tobytes())
                    expected[cohort+'/'+name]=[float(losses[name][i,j]) for i,j in indices]
        out.writestr('axes.json',json.dumps(spec))
    dest.with_suffix('.expected.json').write_text(json.dumps(expected,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('stage',choices=['prepare','verify']);cli.add_argument('input');cli.add_argument('--out',type=Path);args=cli.parse_args()
    if args.stage=='prepare':prepare(Path(args.input),args.out)
    else:print(json.dumps(verify(io.BytesIO(sys.stdin.buffer.read()) if args.input=='-' else Path(args.input))))
