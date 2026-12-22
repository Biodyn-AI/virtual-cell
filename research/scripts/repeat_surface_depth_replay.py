"""Recompute both family-209 contests from a single table of all singles and mixtures."""
import argparse
import gzip
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scripts.repeat_surface_confirmation_replay import GRID, NOMINEE as PREVIOUS, intervals
from scripts.repeat_surface_replay import PUBLIC, check
from scripts.repeat_surface_sensitivity_replay import WEIGHTS, pooled


PROPOSAL = 'depth_corrected'
ALPHA = .05/(209*210)


def all_scores(blocks,y,grid):
    # pooled() excludes its last column from pairing. Use a disposable copy there
    # to recover every pair, including pairs containing either prospective nominee.
    padded = np.concatenate([*blocks,blocks[-1][-1:]])
    return pooled(padded,y,grid)[:-1]


def contest(names,nominee):
    target = names.index(nominee)
    indices = [i for i in range(len(names)) if i!=target]
    labels = [names[i] for i in indices]
    for k,(i,j) in enumerate(combinations(range(len(names)),2),start=len(names)):
        if target not in (i,j):
            labels.append(names[i]+'+'+names[j])
            indices.append(k)
    labels.append(nominee)
    if len(set(labels))!=len(labels):
        raise ValueError('Duplicate method or pair')
    return labels,indices+[target]


def statistics(loss,names,draws=65536):
    n = len(loss)
    avg = loss.mean(0)
    best = int(avg[:-1].argmin())
    delta = loss[:,:-1]-loss[:,[-1]]
    weights = np.random.default_rng(209).multinomial(n,[1/n]*n,draws).astype(float)/n
    reselected = np.full(draws,np.inf)
    for start in range(0,len(names)-1,32):
        reselected = np.minimum(reselected,(weights @ delta[:,start:start+32]).min(1))
    rival = weights @ loss[:,-1]+reselected
    # Shift the empirical moment bound by its minimum to avoid overflowing exp.
    support = delta.min(0)
    scale = np.maximum(1e-12,delta.std(0))
    z = (delta-support)/scale
    lower = support.copy()
    for t in np.geomspace(.05,100,96):
        log_mean = np.log(np.exp(-t*z).mean(0))
        lower = np.maximum(lower,support + scale*(np.log(ALPHA/delta.shape[1])/n-log_mean)/t)
    omitted = [float(np.delete(delta,i,axis=0).mean(0).min()) for i in range(n)]
    gain = avg[best]-avg[-1]
    return dict(donors=n, competitors=len(names)-1,draws=draws,seed=209,winner=names[best],
                rank=1+int((avg<avg[-1]).sum()),loss=avg[-1],rival_loss=avg[best],gain=gain,
                percent=100*gain/avg[best],**intervals(reselected),leave_one_gain=omitted,
                percent_uncertainty=intervals(100*reselected/rival) if np.all(rival>0) else None,
                serial_alpha=ALPHA,serial_bootstrap_lower=lower.min(),
                donor_gains_vs_point_rival=delta[:,best].tolist())


def donor(root,key,bank,names):
    filename = key+'.npz'
    digest = hashlib.sha256((root/'calibration'/filename).read_bytes()).hexdigest()
    with np.load(root/'outcomes'/filename) as z:
        ids,y = z['ids'],z['y']
    if ids.shape!=(768,) or len(set(ids))!=768 or y.shape!=(768,7) or not np.isfinite(y).all() or y.min()<0:
        raise ValueError(f'Bad saved outcome for {key}')
    blocks,labels = [],[]
    for group in ('traditional',*('public/'+k for k in PUBLIC),'neural','confirmation',
                  'sensitivity','depth_predictions'):
        with np.load(root/group/filename) as z:
            np.testing.assert_array_equal(z['ids'],ids)
            expected = bank['entries'][key] if group=='sensitivity' else digest
            if z['source'].item()!=expected:
                raise ValueError(f'Input digest mismatch in {group}/{key}')
            methods = z['names'].tolist() if 'names' in z else [group.split('/')[-1]]
            block = z['cdf']
            block = block[None] if block.ndim==3 else block
            if block.shape!=(len(methods),768,7,len(GRID)-1):
                raise ValueError(f'Unexpected CDF shape in {group}/{key}')
            labels.extend(methods)
            blocks.append(block)
    if (labels!=names or len(blocks[-1])!=3 or len(blocks[-2])!=28
            or hashlib.sha256(np.ascontiguousarray(np.concatenate(blocks[:-2]))).hexdigest()!=bank['entries'][key]):
        raise ValueError(f'Bank mismatch for {key}')
    for block in blocks[-2:]:
        if block.dtype!=np.float32 or not (block.min()>=0 and block.max()<=1 and np.diff(block).min()>=-1e-6):
            raise ValueError(f'Invalid distribution in {key}')
    return all_scores(blocks,y,GRID)


def replay(root,report):
    if report['protocol']!=209 or report['nominee']!=PROPOSAL or set(report['sites'])!={'Oxford','Cambridge'}:
        raise ValueError('Unexpected family or sites')
    sites = {}
    for site,saved in report['sites'].items():
        bank = json.loads((root/(site+'_bank.json')).read_text())
        names = [*bank['methods'],*json.loads(WEIGHTS.read_text()),'adapted','shared_only',PROPOSAL]
        keys = sorted(bank['entries'])
        if (len(names)!=96 or names[64]!=PREVIOUS or saved['donors']!=keys
                or not all(k.startswith(site+'-') for k in keys)):
            raise ValueError(f'Invalid donor or method registration in {site}')
        rows = []
        for key in keys:
            rows.append(donor(root,key,bank,names))
            if len(rows)%10==0:
                print(site,len(rows),'donors replayed',flush=True)
        scores = np.asarray(rows)
        summary = sites[site] = {}
        for label,target in [('primary',PROPOSAL),('previous',PREVIOUS)]:
            methods,indices = contest(names,target)
            selected = scores[:,indices]
            prefix = '' if label=='primary' else 'previous_'
            if saved[prefix+'methods']!=methods:
                raise ValueError(f'Unexpected {label} column order')
            check({prefix+'scores':selected},saved)
            summary[prefix+'max_absolute_error'] = float(np.abs(selected-saved[prefix+'scores']).max())
            stats = statistics(selected,methods)
            check(stats,saved[label])
            summary[label] = stats
    return dict(protocol=209,nominee=PROPOSAL,previous=PREVIOUS,sites=sites)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('score_gz',type=Path)
    cli.add_argument('report_json',type=Path)
    args = cli.parse_args()
    payload = args.score_gz.read_bytes()
    audit = replay(args.root,json.loads(gzip.decompress(payload)))
    audit['score_sha256'] = hashlib.sha256(payload).hexdigest()
    args.report_json.write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
