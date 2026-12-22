"""Recalculate matched-screen differences using only Python's standard library."""
from array import array
import gzip
import json
from math import isfinite
import sys


def evaluate(stream):
    info=json.loads(stream.readline())
    cols=info['targets'];patients=info['patients'];individual=[];library_mae={lib:[[],[]] for lib in ('Avana','Humagne-CD')}
    for patient in patients:
        matrices=[]
        for _ in range(6):
            v=array('d');v.frombytes(stream.read(8*cols))
            if sys.byteorder!='little':v.byteswap()
            if len(v)!=cols:raise ValueError('Truncated numerical stream')
            matrices.append(v)
        idx=[i for i in range(cols) if isfinite(matrices[0][i]) and isfinite(matrices[3][i])]
        if not idx:raise ValueError('No common targets')
        differences=[]
        for offset,lib in ((0,'Avana'),(3,'Humagne-CD')):
            y,learned,fixed=matrices[offset:offset+3]
            losses=[sum(abs(y[i]-p[i]) for i in idx)/len(idx) for p in (learned,fixed)]
            for k,loss in enumerate(losses):library_mae[lib][k].append(loss)
            differences.append(losses[0]-losses[1])
        individual.append(differences[0]-differences[1])
    if stream.read(1):raise ValueError('Trailing numerical bytes')
    return dict(patients=patients,targets=cols,interactions=individual,mean=sum(individual)/len(individual),positives=sum(d>0 for d in individual),
                library_learned_fixed={k:[sum(v)/len(v) for v in group] for k,group in library_mae.items()})


if __name__=='__main__':
    with gzip.GzipFile(fileobj=sys.stdin.buffer) as source: print(json.dumps(evaluate(source),allow_nan=False))
