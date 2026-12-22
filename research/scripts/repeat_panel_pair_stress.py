"""Family 210 supplemental test against all recoverable UK-trained pair weights."""
import argparse
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from scripts.repeat_panel_scores import compare, SITES


UK = {'Cambridge':42,'Oxford':108}
FROZEN = Path('results/repeat_panel_pair_coefficients.json')
FROZEN_HASH = '769fc0c8345cd4f67a0b211e8c47b42bfb777443b7637e550b912dbca7439d22'
MISSING = 'compact_0.001+depth_corrected'
ADDED = ['contrast','background','thinning','fixed_30','pooled_mix',
         'ridge_mix_0.001','ridge_mix_0.005','new_mean']


def pairs(names):
    return [a+'+'+b for a,b in combinations(names,2)]


def fit(history,specialist):
    """Minimize the mean of the two historical laboratory losses, one pair at a time."""
    names = history['Cambridge']['methods'][:95]+['depth_corrected','cytovi']
    pair_names = [k for k in pairs(names) if k!=MISSING]
    if len(set(names))!=97 or len(pair_names)!=4655:
        raise ValueError('Historical panel changed')
    pooled = {}
    counts = {}
    for site in UK:
        old,extra = history[site],specialist[site]
        counts[site] = n = len(old['donors'])
        if old['donors']!=extra['donors'] or not n or len(set(old['donors']))!=n:
            raise ValueError('Unmatched UK donors')
        losses = {}
        for keys,rows in ((old['methods'],old['scores']),
                          (old['previous_methods'],old['previous_scores']),
                          (extra['added'],extra['additional_scores'])):
            matrix = np.asarray(rows)
            if matrix.shape!=(n,len(keys)) or not np.isfinite(matrix).all():
                raise ValueError('Invalid historical loss table')
            for key,values in zip(keys,matrix.T,strict=True):
                # CytoVI was first in the historical pairs and is last here.
                if key.startswith('cytovi+'):
                    key = key.split('+')[1]+'+cytovi'
                if key in losses and np.max(np.abs(values-losses[key]))>1e-12:
                    raise ValueError('Discordant shared UK score')
                losses[key] = values
        if set(losses)!=set(names+pair_names):
            raise ValueError('Unexpected or missing UK pair')
        for key,row in losses.items():
            pooled[key] = pooled.get(key,0.)+.5*float(row.mean())
    weights = {}
    for pair in pair_names:
        left,right = pair.split('+')
        a,b = pooled[left],pooled[right]
        distance = 2*(a+b)-4*pooled[pair]
        if distance < -1e-12:
            raise ValueError('Invalid UK midpoint')
        weight = .5 if distance<=1e-14 else .5+(a-b)/(2*distance)
        weights[pair] = min(1.,max(0.,weight))
    return dict(singles=names,second_weight=weights,donors=counts)


def freeze():
    """Only these two UK archives enter training. Never replace frozen coefficients."""
    raw = (FROZEN.parent/'repeat_surface_depth_scores.json.gz').read_bytes()
    extra = (FROZEN.parent/'repeat_surface_specialist.json.gz').read_bytes()
    old,supplement = (json.loads(gzip.decompress(blob)) for blob in (raw,extra))
    if old['protocol']!=209 or sha256(raw).hexdigest()!=supplement['symmetric_sha256']:
        raise ValueError('Mismatched UK archives')
    spec = fit(old['sites'],supplement['sites'])
    if spec['donors']!=UK:
        raise ValueError('Unexpected calibration counts')
    spec.update(protocol=210,depth_sha256=sha256(raw).hexdigest(),specialist_sha256=sha256(extra).hexdigest())
    encoded = (json.dumps(spec,indent=2,allow_nan=False)+'\n').encode()
    if sha256(encoded).hexdigest()!=FROZEN_HASH:
        raise ValueError('Recomputed coefficients differ from frozen calibration')
    if FROZEN.exists():
        if FROZEN.read_bytes()!=encoded:
            raise ValueError('Frozen weights differ')
    else:
        FROZEN.write_bytes(encoded)
    print(sha256(encoded).hexdigest())


def reconstruct(methods,scores,spec):
    names = spec['singles']+ADDED
    if methods!=names+pairs(names)+['consensus'] or len(set(methods))!=5566:
        raise ValueError('Unexpected primary method order')
    pair_names = [k for k in pairs(spec['singles']) if k!=MISSING]
    if set(spec['second_weight'])!=set(pair_names) or len(pair_names)!=4655:
        raise ValueError('Incomplete frozen pairs')
    w = np.array([spec['second_weight'][k] for k in pair_names])
    if not np.all((0<=w)&(w<=1)):
        raise ValueError('Invalid mixing fractions')
    index = {name:i for i,name in enumerate(methods)}
    a,b = np.transpose([[index[name] for name in pair.split('+')] for pair in pair_names])
    h = [index[pair] for pair in pair_names]
    distance = 2*(scores[:,a]+scores[:,b])-4*scores[:,h]
    if not np.isfinite(distance).all() or distance.min() < -1e-12:
        raise ValueError('Invalid target midpoint')
    loss = (1-w)*scores[:,a]+w*scores[:,b]-w*(1-w)*distance
    return ['uk:'+pair for pair in pair_names],loss


def evaluate(primary,spec):
    if (primary['protocol']!=210 or primary['nominee']!='consensus'
            or set(primary['sites'])!=set(SITES) or spec['protocol']!=210 or spec['donors']!=UK):
        raise ValueError('Wrong protocol or sites')
    sites = {}
    for site,n in SITES.items():
        study = primary['sites'][site]
        scores = np.asarray(study['scores'])
        if (len(study['donors'])!=n or len(set(study['donors']))!=n
                or scores.shape!=(n,5566) or not np.isfinite(scores).all()):
            raise ValueError('Invalid primary score table')
        methods = study['methods']
        added,loss = reconstruct(methods,scores,spec)
        expanded = compare(np.c_[scores[:,:-1],loss,scores[:,-1]],
                           methods[:-1]+added+methods[-1:],draws=65536,detailed=True)
        reference = study['primary']
        if (reference['seed']!=210 or reference['draws']!=65536 or reference['competitors']!=5565
                or abs(reference['loss']-expanded['loss'])>1e-12
                or expanded['gain']>reference['gain']+1e-12):
            raise ValueError('Inconsistent primary comparison')
        sites[site] = dict(donors=study['donors'],added=added,additional_scores=loss.tolist(),expanded=expanded)
    return dict(protocol=210,nominee='consensus',sites=sites)


def run(source,output):
    weights = FROZEN.read_bytes()
    if sha256(weights).hexdigest()!=FROZEN_HASH:
        raise ValueError('Unexpected frozen coefficients')
    raw = source.read_bytes()
    report = evaluate(json.loads(gzip.decompress(raw)),json.loads(weights))
    report.update(primary_sha256=sha256(raw).hexdigest(),coefficients_sha256=sha256(weights).hexdigest())
    encoded = json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
    if output.exists():
        if gzip.decompress(output.read_bytes())!=encoded:
            raise ValueError('Existing stress report differs')
    else:
        output.write_bytes(gzip.compress(encoded,mtime=0))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--freeze',action='store_true')
    cli.add_argument('primary',nargs='?',type=Path)
    cli.add_argument('output',nargs='?',type=Path)
    args = cli.parse_args()
    if args.freeze and args.primary is None:
        freeze()
    elif not args.freeze and args.output is not None:
        run(args.primary,args.output)
    else:
        cli.error('Choose either --freeze or primary.json.gz output.json.gz')
