"""Reconstruct family 210 scores and paired intervals from the authorized CDF banks."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.repeat_surface_confirmation_replay import GRID, columns, grouped, intervals, shuffled_scores
from scripts.repeat_surface_data import TARGETS
from scripts.repeat_surface_replay import check
from scripts.repeat_surface_sensitivity_replay import pooled


SIZES = {'NIH':17, 'Xvir':24}
ALPHA = .05/(210*211)


def banks(root):
    expected = json.loads((root/'authorized.json').read_bytes())['banks']
    if set(expected) != set(SIZES):
        raise ValueError('Missing dual-site authorization')
    registered = {}
    for site in SIZES:
        raw = (root/(site+'_bank.json')).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected[site]:
            raise ValueError(f'Unrecognized {site} bank digest')
        bank = json.loads(raw)
        if (bank['nominee'] != bank['methods'][-1]
                or any(previous['methods'] != bank['methods'] for previous in registered.values())):
            raise ValueError('Sites did not register the same methods and nominee')
        registered[site] = bank
    return registered


def conventional(names, methods):
    labels = columns([*names[:38], 'cytovi', names[-1]])
    positions = {key:i for i,key in enumerate(methods)}
    if len(set(labels)) != 781 or not set(labels) <= positions.keys():
        raise ValueError('Conventional and public competitor mismatch')
    return labels, [positions[key] for key in labels]


def per_marker(cdf, y, grid):
    """Use CDF moments and target cross terms independently for each marker."""
    return np.array([pooled(cdf[:,:,j:j+1],y[:,j:j+1],grid) for j in range(y.shape[1])])


def donor(root, key, bank, rng):
    filename = key+'.npz'
    source = root/'calibration'/filename
    with np.load(source) as sample:
        ids, ref = sample['ids'], sample['reference_ids']
    if ids.shape != (768,) or ref.shape != (128,) or len(set(ids)|set(ref)) != 896:
        raise ValueError(f'Invalid reference or query identifiers for {key}')
    with np.load(root/'final'/filename) as predictions:
        if (predictions['names'].tolist() != bank['methods']
                or predictions['source'].item() != hashlib.sha256(source.read_bytes()).hexdigest()
                or not np.array_equal(predictions['ids'],ids)):
            raise ValueError(f'Unmatched forecast packet for {key}')
        cdf = np.ascontiguousarray(predictions['cdf'])
    if (cdf.shape != (len(bank['methods']),768,7,len(GRID)-1) or cdf.dtype != np.float32
            or hashlib.sha256(cdf).hexdigest() != bank['entries'][key]
            or not (cdf.min()>=0 and cdf.max()<=1 and np.diff(cdf).min()>=-1.e-5)):
        raise ValueError(f'Invalid sealed CDF array for {key}')
    with np.load(root/'outcomes'/filename) as observed:
        y = observed['y']
        if (not np.array_equal(observed['ids'],ids) or y.shape != (768,7)
                or y.dtype.kind not in 'ui' or y.min()<0):
            raise ValueError(f'Unmatched outcome packet for {key}')
    median = GRID[(cdf<.5).sum(-1)]
    errors = np.abs(np.log1p(median)-np.log1p(y.astype(float))).mean((1,2))
    return (per_marker(cdf,y,GRID), errors, shuffled_scores(cdf[-1],y,GRID,rng),
            (y>GRID[-1]).sum(0))


def verify(loss, names, expected, draws=65536):
    """Bootstrap paired margins, reselecting the leading rival at every draw."""
    n,m = loss.shape
    means = loss.mean(0)
    best = int(means[:-1].argmin())
    gain = means[best]-means[-1]
    delta = loss[:,:-1]-loss[:,[-1]]
    weights = np.random.default_rng(210).multinomial(n,[1/n]*n,draws)/n
    minima = np.full(draws,np.inf)
    fixed = expected.get('every_fixed_rival')
    if fixed is not None and set(fixed) != set(names[:-1]):
        raise ValueError('Wrong fixed-rival list')
    for start in range(0,m-1,32):
        block = weights @ delta[:,start:start+32]
        minima = np.minimum(minima,block.min(1))
        if fixed is not None:
            bounds = intervals(block)
            for j in range(block.shape[1]):
                k = start+j
                check(dict(loss=means[k],gain=means[k]-means[-1],
                           **{key:limits[j] for key,limits in bounds.items()}),fixed[names[k]])
    reference = minima + weights @ loss[:,-1]
    # Shift by the column minima so that all terms in each exponential are nonpositive.
    support = delta.min(0)
    scale = np.maximum(delta.std(0),1e-12)
    z = (delta-support)/scale
    lower = support.copy()
    for t in np.geomspace(.05,100,96):
        log_mean = np.log(np.exp(-t*z).mean(0))
        lower = np.maximum(lower,support + scale*(np.log(ALPHA/(m-1))/n-log_mean)/t)
    omitted = [np.delete(delta,k,axis=0).mean(0).min() for k in range(n)]
    actual = dict(donors=n, competitors=m-1, draws=draws, seed=210, winner=names[best],
                  rank=1+int((means<means[-1]).sum()),loss=means[-1],rival_loss=means[best],
                  gain=gain,percent=100*gain/means[best],**intervals(minima),
                  percent_uncertainty=intervals(100*minima/reference) if np.all(reference>0) else None,
                  serial_alpha=ALPHA,serial_bootstrap_lower=lower.min(),leave_one_gain=omitted,
                  donor_gains_vs_point_rival=delta[:,best].tolist())
    check(actual,expected)
    return actual


def site_replay(root, site, bank, saved):
    names = bank['methods']
    methods = columns(names)
    keys = sorted(bank['entries'])
    roster = json.loads((root/(site+'.json')).read_bytes())
    if (len(names)<98 or len(set(methods))!=len(methods) or saved['methods']!=methods
            or len(keys)!=SIZES[site] or keys!=saved['donors'] or keys!=sorted(roster['donors'])
            or roster['site']!=site or any(not k.startswith(site+'-') for k in keys)):
        raise ValueError(f'Unregistered methods or donors at {site}')
    pools = [roster['donors'][k]['pool'] for k in keys]
    if saved.get('pools',pools) != pools:
        raise ValueError('Processing groups changed')
    rng = np.random.default_rng(20261214210)
    rows = [donor(root,key,bank,rng) for key in keys]
    markers, medians, shuffles, above = map(np.array,zip(*rows))
    scores = markers.mean(1)
    arrays = dict(scores=scores)
    for field,computed in [('marker_scores',markers),('median_errors',medians),
                           ('shuffle_scores',shuffles)]:
        if field in saved:
            arrays[field] = computed
    for key in ('grid_overflow','counts_above_grid'):
        if key in saved:
            arrays[key] = above.sum(0) if np.shape(saved[key]) == (7,) else above
    if any(values.shape != np.shape(saved[key]) for key,values in arrays.items()):
        raise ValueError(f'Score table dimensions disagree at {site}')
    check(arrays,saved)
    primary = verify(scores,methods,saved['primary'])
    singles = np.column_stack((scores[:,:len(names)-1],scores[:,-1]))
    public,indices = conventional(names,methods)
    single = verify(singles,names,saved['single'])
    public_stats = verify(scores[:,indices],public,saved['conventional'])
    technical = verify(grouped(scores,pools),methods,saved['technical_groups'],16384)
    median_stats = verify(medians,names,saved['median_singles'])
    by_marker = {k:verify(markers[:,i],methods,saved['by_marker'][k],8192)
                 for i,k in enumerate(TARGETS)}
    identity = np.column_stack((shuffles.mean(1),scores[:,-1]))
    assignment = verify(identity,['random',names[-1]],saved['assignment'])
    assignment['permutation_p'] = float((1+(shuffles.mean(0)<=scores[:,-1].mean()).sum())/1001)
    check(assignment,saved['assignment'])
    return dict(primary=primary,single=single,conventional=public_stats,technical_groups=technical,
                median_singles=median_stats,by_marker=by_marker,assignment=assignment,
                max_absolute_deltas={k:float(np.abs(a-saved[k]).max()) for k,a in arrays.items()},
                grid_overflow_by_marker=above.sum(0).tolist(),
                bank_sha256=hashlib.sha256((root/(site+'_bank.json')).read_bytes()).hexdigest())


def replay(root, report):
    registered = banks(root)
    nominee = registered['NIH']['nominee']
    if (report['protocol']!=210 or set(report['sites'])!=set(SIZES) or report['nominee']!=nominee
            or report.get('markers',list(TARGETS))!=list(TARGETS)
            or report.get('grid',GRID.tolist())!=GRID.tolist()):
        raise ValueError('Wrong panel study or nomination')
    sites = {}
    for site,bank in registered.items():
        sites[site] = site_replay(root,site,bank,report['sites'][site])
        print(site,'verified all scores and paired intervals',flush=True)
    return dict(protocol=210,nominee=nominee,sites=sites)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('score_gz',type=Path)
    parser.add_argument('report_json',type=Path)
    args = parser.parse_args()
    payload = args.score_gz.read_bytes()
    result = replay(args.root,json.loads(gzip.decompress(payload)))
    result['score_sha256'] = hashlib.sha256(payload).hexdigest()
    args.report_json.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
