"""Recount matched and wrong-patient L200 errors on a separate standard-library runtime."""
import argparse
from array import array
import csv
import io
import json
import math
from pathlib import Path
import sys
import zipfile


def zscore(row):
    mean=math.fsum(row)/len(row)
    centered=[x-mean for x in row]
    sd=math.sqrt(math.fsum(x*x for x in centered)/len(row))
    return [x/sd for x in centered]


def audit(observed,forecasts,labels):
    report={metric:{'matched':[],'wrong':[]} for metric in ('raw','standardized')}
    for i,recipient in enumerate(observed):
        peers=[j for j,label in enumerate(labels) if label==labels[i] and j!=i]
        if not peers:
            continue
        columns=[k for k,value in enumerate(recipient) if math.isfinite(value)]
        truth=[recipient[k] for k in columns]
        normalized=zscore(truth)
        errors={'raw':[], 'standardized':[]}
        for j in [i]+peers:
            proposed=[forecasts[j][k] for k in columns]
            for name,left,right in [('raw',truth,proposed),('standardized',normalized,zscore(proposed))]:
                errors[name].append(math.fsum(abs(a-b) for a,b in zip(left,right))/len(columns))
        for name,values in errors.items():
            report[name]['matched'].append(values[0])
            report[name]['wrong'].append(math.fsum(values[1:])/len(peers))
    scored={}
    for name,pairs in report.items():
        n=len(pairs['matched'])
        if not n:
            scored[name]={'patients':0}
            continue
        matched=math.fsum(pairs['matched'])/n
        wrong=math.fsum(pairs['wrong'])/n
        scored[name]=dict(patients=n,matched_error=matched,expected_wrong_error=wrong,gain=wrong-matched)
    return scored


def prepare(study,output):
    import numpy as np
    with np.load(study/'global_forecasts.npz') as predictions,np.load(study/'held.npz') as outcomes:
        np.testing.assert_array_equal(predictions['ids'],outcomes['ids'])
        np.testing.assert_array_equal(predictions['genes'],outcomes['genes'])
        observations=outcomes['observed']
        proposed=predictions['forecasts'][list(predictions['methods']).index('project')]
        samples=predictions['ids'].tolist()
    with (study/'roster.csv').open() as stream:
        roster={row['ScreenID']:row for row in csv.DictReader(stream)}
    fields=['OncotreeLineage','Library','CellFormat']
    labels={'+'.join(fields[:n]):[' / '.join(roster[s][k] or 'Unknown' for k in fields[:n]) for s in samples] for n in (2,3)}
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as out:
        out.writestr('metadata.json',json.dumps(dict(labels=labels,genes=observations.shape[1],patients=len(samples))))
        out.writestr('measured.f64',observations.astype('<f8').tobytes())
        out.writestr('project.f64',proposed.astype('<f8').tobytes())


def recount(source):
    with zipfile.ZipFile(source) as bundle:
        meta=json.loads(bundle.read('metadata.json'))
        rows=[]
        width=meta['genes']
        for file in ('measured.f64','project.f64'):
            packed=array('d')
            packed.frombytes(bundle.read(file))
            if sys.byteorder!='little':
                packed.byteswap()
            if len(packed)!=width*meta['patients']:
                raise ValueError('Replay matrix shape differs')
            rows.append([packed[i:i+width] for i in range(0,len(packed),width)])
        return {key:audit(rows[0],rows[1],labels) for key,labels in meta['labels'].items()}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='stage',required=True)
    write=sub.add_parser('prepare')
    write.add_argument('study',type=Path)
    write.add_argument('output',type=Path)
    sub.add_parser('recount')
    args=parser.parse_args()
    if args.stage=='prepare':
        prepare(args.study,args.output)
    else:
        print(json.dumps(recount(io.BytesIO(sys.stdin.buffer.read())),allow_nan=False))
