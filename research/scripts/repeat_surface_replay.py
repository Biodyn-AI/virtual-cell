"""Audit the sealed surface-protein report using only saved CDFs, outcomes and banks.json."""
import argparse
import gzip
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist


PUBLIC = ('tabdpt', 'tabicl', 'kumo', 'transfer_tabdpt', 'transfer_tabicl')


def integrate(cdf, y, grid, nominee):
    """Integrate each marginal directly, then use the squared-distance identity for mixtures."""
    width = np.diff(np.log1p(grid))
    rivals = [i for i in range(len(cdf)) if i != nominee]
    i, j = np.asarray(list(combinations(rivals, 2))).T
    scores = []
    for marker, observed in enumerate(y.T):
        f = cdf[:, :, marker, :].astype(float)
        # Each interval [grid[k], grid[k+1]) uses the step at its left endpoint.
        squared = np.where(observed[:,None] > grid[:-1], f**2, (1-f)**2)
        single = (squared @ width).mean(axis=1)
        # L((F+G)/2) = (L(F)+L(G))/2 - integral (F-G)^2 / 4.
        # Evaluate CDF distances directly without an error-vector Gram matrix.
        scaled = (f[rivals] * np.sqrt(width)).reshape(len(rivals), -1)
        distance = pdist(scaled, metric='sqeuclidean') / len(observed)
        scores.append(np.r_[single, (single[i]+single[j])/2 - distance/4])
    return np.asarray(scores)


def donor(root, key, banks, grid):
    with np.load(root/'outcomes'/(key+'.npz')) as archive:
        ids, y = archive['ids'], archive['y']
    if ids.shape != (768,) or y.shape != (768,7) or len(set(ids)) != 768 or not np.isfinite(y).all() or y.min()<0:
        raise ValueError(f'Bad saved outcome in {key}')
    methods, blocks = [], []
    for group in ('traditional', *('public/'+k for k in PUBLIC), 'neural'):
        with np.load(root/group/(key+'.npz')) as archive:
            np.testing.assert_array_equal(archive['ids'], ids)
            labels = archive['names'].tolist() if 'names' in archive else [group.split('/')[-1]]
            methods.extend(labels)
            block = archive['cdf']
            block = block[None] if block.ndim == 3 else block
            if block.shape != (len(labels),768,7,len(grid)-1):
                raise ValueError(f'CDF dimensions disagree for {key} {group}')
            blocks.append(block)
    cdf = np.ascontiguousarray(np.concatenate(blocks))
    del blocks
    if methods != banks['methods'] or hashlib.sha256(cdf).hexdigest() != banks[key]:
        raise ValueError(f'Forecast seal mismatch for {key}')
    return integrate(cdf, y, grid, methods.index(banks['nominee'])), (y > grid[-1]).sum(0)


def quantiles(x):
    a,b,c,d = np.percentile(x,[.3125,2.5,97.5,99.6875])
    return dict(interval95=[b,c],interval99_375=[a,d])


def resample(loss, names, nominee, draws=65536, fixed=None):
    """Resample margins instead of separately resampling errors and subtracting them."""
    n = len(loss)
    rivals = np.delete(np.arange(len(names)),nominee)
    margins = loss[:,rivals] - loss[:,nominee,None]
    avg = loss.mean(0)
    best = rivals[np.argmin(avg[rivals])]
    gain = avg[best]-avg[nominee]
    weights = np.random.default_rng(201).multinomial(n, [1/n]*n, draws).astype(float)/n
    minimum = np.full(draws,np.inf)
    for start in range(0,len(rivals),16):
        batch = weights @ margins[:,start:start+16]
        minimum = np.minimum(minimum,batch.min(axis=1))
        if fixed is not None:
            a,b,c,d = np.percentile(batch,[.3125,2.5,97.5,99.6875],axis=0)
            for j,col in enumerate(rivals[start:start+16]):
                check(dict(loss=avg[col],gain=avg[col]-avg[nominee],interval95=[b[j],c[j]],
                           interval99_375=[a[j],d[j]]),fixed[names[col]])
    denominator = minimum + weights @ loss[:,nominee]
    # Recompute the serial bound after shifting each margin by its observed minimum.
    alpha = .05/(201*202)
    scale = np.maximum(margins.std(0),1e-12)
    support = margins.min(0)
    z = (margins-support)/scale
    lower = support.copy()
    for t in np.geomspace(.05,100,96):
        log_mean = np.log(np.exp(-t*z).mean(0))
        lower = np.maximum(lower,support + scale*(np.log(alpha/len(rivals))/n-log_mean)/t)
    return dict(donors=n, competitors=len(rivals), draws=draws, seed=201, winner=names[best],
                rank=int(1+np.count_nonzero(avg<avg[nominee])),loss=avg[nominee],rival_loss=avg[best],
                gain=gain, percent=100*gain/avg[best], **quantiles(minimum),
                percent_uncertainty=quantiles(100*minimum/denominator) if denominator.min()>0 else None,
                serial_alpha=alpha, serial_bootstrap_lower=lower.min())


def check(actual, reference):
    for field,value in actual.items():
        expected = reference[field]
        if isinstance(value,dict):
            check(value,expected)
        elif isinstance(value,(str,int)) or value is None:
            if value != expected:
                raise ValueError(f'{field} mismatch: {value!r} vs {expected!r}')
        else:
            np.testing.assert_allclose(value, expected, rtol=1e-9, atol=1e-10, err_msg=field)


def replay(root, report):
    raw = (root/'banks.json').read_bytes()
    banks = json.loads(raw)
    names = banks['methods']
    nominee = names.index(banks['nominee'])
    rivals = names[:nominee]+names[nominee+1:]
    methods = names + ['+'.join(pair) for pair in combinations(rivals,2)]
    grid = np.asarray(report['grid'],dtype=np.int64)
    if (report['nominee'] != names[nominee] or len(set(methods)) != len(methods)
            or report['protocol'] != 201 or np.any(np.diff(grid)<=0) or grid.tolist()!=report['grid']):
        raise ValueError('Invalid nomination, columns, protocol or grid')
    verified = {}
    for site,n in [('Novartis',16),('FredHutch',11)]:
        summary = report['sites'][site]
        keys = sorted(k for k in banks if k.startswith(site+'-'))
        if len(keys) != n or keys != summary['donor_ids'] or methods != summary['methods']:
            raise ValueError(f'Unexpected rows or methods at {site}')
        markers, above = zip(*(donor(root,k,banks,grid) for k in keys))
        scores = np.mean(markers,axis=1)
        check(dict(scores=scores,per_marker_scores=markers,counts_above_grid=above,query_cells=n*768),summary)
        computed = resample(scores,methods,nominee,fixed=summary['primary']['every_fixed_rival'])
        check(computed,summary['primary'])
        omitted = np.array([np.delete(scores,k,axis=0).mean(0) for k in range(n)])
        check(dict(leave_one_gain=np.delete(omitted,nominee,axis=1).min(1)-omitted[:,nominee],
                   donor_gains_vs_point_rival=scores[:,methods.index(computed['winner'])]-scores[:,nominee]),
              summary['primary'])
        verified[site] = dict(**computed, pairs=len(methods)-len(names),
                              max_abs_donor_delta=float(np.max(np.abs(scores-summary['scores']))),
                              max_abs_marker_delta=float(np.max(np.abs(np.asarray(markers)-summary['per_marker_scores']))))
    return dict(nominee=names[nominee],banks_sha256=hashlib.sha256(raw).hexdigest(),sites=verified)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('report',type=Path)
    cli.add_argument('output',type=Path)
    args = cli.parse_args()
    payload = args.report.read_bytes()
    audit = replay(args.root,json.loads(gzip.decompress(payload)))
    audit['report_sha256'] = hashlib.sha256(payload).hexdigest()
    args.output.write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
    print(args.output,'verified both sites')
