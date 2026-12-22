"""Summarize within-experiment agreement across the four independent WTC-11 library suffixes."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from competitive_crispri import dump, load


def directional(query, candidate, targets, genes):
    scores = np.zeros((len(targets),len(targets)), dtype=float)
    error = np.empty(len(targets), dtype=float)
    genes = np.asarray(genes)
    for i, target in enumerate(targets):
        mask = genes != target
        x = query[i,mask].astype(float)
        y = candidate[:,mask].astype(float)
        error[i] = np.abs(x-y[i]).mean()
        x -= x.mean()
        y -= y.mean(axis=1,keepdims=True)
        denom = np.linalg.norm(x)*np.linalg.norm(y,axis=1)
        scores[i] = np.divide(y@x, denom, out=np.zeros(len(y)), where=denom>1e-12)
    return scores,error


def contrast(matrix):
    n = len(matrix)
    diagonal = np.diag(matrix)
    off = matrix.sum()-diagonal.sum()
    matched = float(diagonal.mean())
    different = float(off/(n*(n-1)))
    gap = matched-different
    out = dict(matched=matched,mismatched=different,advantage=gap)
    if n>=3:
        left = (diagonal.sum()-diagonal)/(n-1)
        wrong = (off-matrix.sum(0)-matrix.sum(1)+2*diagonal)/((n-1)*(n-2))
        deletion = left-wrong
        se = float(np.std(deletion)*np.sqrt(n-1))
        out.update(jackknife_se=se,jackknife_normal_95=[gap-1.96*se,gap+1.96*se])
    return out


def analyze(profiles, forecast, output):
    seal = load(forecast)
    with np.load(profiles) as bank:
        genes = bank['genes'].tolist()
        summary = {}
        for depth in ('h1_depth','wtc_depth'):
            pairs = {}
            for a,b in combinations(('1','2','3','4'),2):
                left, right = bank['targets_'+a].tolist(),bank['targets_'+b].tolist()
                common = [t for t in seal['targets'] if t in left and t in right]
                record = dict(n=len(common),targets=common)
                if len(common)>=2:
                    x = bank[depth+'_'+a][[left.index(t) for t in common]]
                    y = bank[depth+'_'+b][[right.index(t) for t in common]]
                    if not np.isfinite(x).all() or not np.isfinite(y).all():
                        raise ValueError('Nonfinite expression profile in eligible library panel')
                    xy, error = directional(x,y,common,genes)
                    yx, _ = directional(y,x,common,genes)
                    # Each direction uses its own query-specific gene exclusion.
                    record.update(contrast((xy+yx)/2),mae=float(error.mean()))
                pairs[a+'_'+b] = record
            summary[depth] = pairs
    dump(output,dict(primary='h1_depth/1_2',genes=len(genes),scores=summary))
    for depth,pairs in summary.items():
        print(depth,[(k,v['n'],round(v.get('matched',0),4),round(v.get('advantage',0),4)) for k,v in pairs.items()],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('profiles','forecast','output'):cli.add_argument(name,type=Path)
    args=cli.parse_args()
    analyze(args.profiles,args.forecast,args.output)
