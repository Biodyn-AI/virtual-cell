"""Audit which part of the distributional accuracy gain survives conditioning on visible totals."""
import argparse
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.repeat_expanded_check import WEIGHTS, WEIGHT_HASH
from scripts.repeat_panel_scores import load_forecast
from scripts.repeat_residual_diagnosis import resolve as original
from scripts.repeat_sparse_score import load_forecast as sparse_forecast
from scripts.repeat_surface_score import WIDTHS, GRID, intervals


def strata(visible):
    if visible.ndim!=2 or visible.dtype.kind not in 'ui' or visible.min()<0:
        raise ValueError('Require raw nonnegative input counts')
    depth = visible.sum(1,dtype=np.int64)
    if depth.min()<=0:
        raise ValueError('Require nonzero signal in visible counts')
    broad = np.floor(4*np.log2(depth)).astype(int)
    pairs = np.c_[depth,np.count_nonzero(visible,axis=1)]
    return np.unique(broad,return_inverse=True)[1],np.unique(pairs,axis=0,return_inverse=True)[1]


def components(cdf,y,groups):
    """Split the residual into the donor mean, group deviation and within-group remainder."""
    residual = np.subtract(cdf,y[...,None]<=GRID[:-1],dtype=np.float64)
    counts = np.bincount(groups)
    average = np.zeros((len(counts),*residual.shape[1:]))
    np.add.at(average,groups,residual)
    average /= counts[:,None,None]
    centered = residual-average[groups]
    mean = residual.mean(0)
    total = np.square(residual).mean(0)@WIDTHS
    offset = np.square(mean)@WIDTHS
    between = np.square(average[groups]-mean).mean(0)@WIDTHS
    within = np.square(centered).mean(0)@WIDTHS
    np.testing.assert_allclose(total,offset+between+within,atol=1.e-12,rtol=0.)
    return np.stack((total,offset,between,within))


def resolve(key,bank,weights):
    if key.startswith(('25:', '75:')):
        label,names = key.split(':')
        a,b = names.split('+')
        mix = float(label)/100
        return mix*bank[a].astype(float)+(1-mix)*bank[b].astype(float)
    return original(key,bank,weights)


def summarize(table,names,keys,seed):
    # Hold the globally selected rival fixed for interpretation of its components.
    count = len(table)
    draws = np.random.default_rng(seed).multinomial(count,[1/count]*count,65536)/count
    stats = {}
    for j,key in enumerate(keys[:-1]):
        delta = table[:,j]-table[:,-1]
        comparisons = {}
        for i,label in enumerate(['all',*names]):
            cells = delta[:,:,i-1] if i else delta.mean(2)
            comparisons[label] = {part:dict(gain=float(v.mean()),improved=int((v>0).sum()),
                                            **intervals(draws@v,two_sites=True))
                                  for part,v in zip(('total','donor','between','within'),cells.T,strict=True)}
        stats[key] = comparisons
    return stats


def measure(root,archive):
    replay = json.loads((root/'replay.json').read_bytes())
    digest = sha256(archive).hexdigest()
    if replay['score_sha256']!=digest or sha256(WEIGHTS.read_bytes()).hexdigest()!=WEIGHT_HASH:
        raise ValueError('Require replayed scores and sealed historical coefficients')
    report = json.loads(gzip.decompress(archive))
    protocol = report['protocol']
    if (protocol not in (211,212,213,214,215) or replay['protocol']!=protocol
            or set(replay['sites'])!=set(report['sites'])):
        raise ValueError('Unexpected replay or acquisition')
    read = partial(sparse_forecast,protocol=protocol) if protocol>=213 else load_forecast
    weights = json.loads(WEIGHTS.read_bytes())['second_weight']
    studies = {}
    for label,study in report['sites'].items():
        site = label.removesuffix('_all')
        raw = (root/(site+'_bank.json')).read_bytes()
        if sha256(raw).hexdigest()!=replay['sites'][label]['bank_sha256']:
            raise ValueError('Changed bank of predictions')
        registered = json.loads(raw)
        strongest = study['primary']['winner']
        public = study['conventional']['winner']
        keys = list(dict.fromkeys([strongest,public,report['nominee']]))
        indices = [study['methods'].index(k) for k in keys]
        rows = {'band':[],'exact':[]}
        sizes = {k:[] for k in rows}
        for j,token in enumerate(study['donors']):
            path = root/'calibration'/(token+'.npz')
            ids,all_cdf = read(root,path,registered)
            bank = dict(zip(registered['methods'],all_cdf,strict=True))
            chosen = [resolve(key,bank,weights) for key in keys]
            with np.load(path) as sample, np.load(root/'outcomes'/path.name) as measured:
                np.testing.assert_array_equal(ids,measured['ids'])
                y = measured['y']
                grouping = strata(sample['query'])
            for setting,groups in zip(rows,grouping,strict=True):
                values = np.stack([components(cdf,y,groups) for cdf in chosen])
                expected = np.asarray(study['marker_scores'][j])[:,indices]
                np.testing.assert_allclose(values[:,0].T,expected,rtol=0.,atol=1.e-11)
                rows[setting].append(values)
                counts = np.bincount(groups)
                sizes[setting].append([int((counts>1).sum()),int(counts[counts>1].sum()),len(counts)])
            del all_cdf,bank,chosen
            if (j+1)%10==0:print(label,j+1,flush=True)
        detail = {}
        for setting,items in rows.items():
            n,movable,groups = np.sum(sizes[setting],0)
            detail[setting] = dict(comparable_groups=int(n),comparable_cells=int(movable),
                                   groups=int(groups),num_cells=len(items)*768,
                                   contrasts=summarize(np.asarray(items),report['markers'],keys,protocol))
        studies[label] = dict(donors=len(study['donors']),strongest=strongest,public=public,**detail)
    return dict(protocol=protocol,exploratory=True,score_sha256=digest,sites=studies)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('archive',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    raw = json.dumps(measure(args.root,args.archive.read_bytes()),indent=2,allow_nan=False)+'\n'
    if args.output.exists() and args.output.read_text()!=raw:
        raise ValueError('Different stored decomposition')
    if not args.output.exists():
        args.output.write_text(raw)
