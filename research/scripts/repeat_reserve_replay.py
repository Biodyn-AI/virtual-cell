"""Reproduce the family 211 participant scores and bootstrap reports from sealed forecasts."""

import argparse
import gzip
from hashlib import file_digest, sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from scripts.repeat_expanded_check import WEIGHTS, WEIGHT_HASH
from scripts.repeat_panel_replay import GRID, columns, conventional, donor, intervals
from scripts.repeat_surface_data import TARGETS
from scripts.repeat_surface_replay import check


SITES = ('Newcastle', 'MGB')
NOMINEE = 'population'
ALPHA = .05/(211*212)
ADDED = ['contrast', 'background', 'thinning', 'fixed_30', 'pooled_mix',
         'ridge_mix_0.001', 'ridge_mix_0.005', 'new_mean', 'consensus']


def coefficients(names):
    raw = WEIGHTS.read_bytes()
    if sha256(raw).hexdigest() != WEIGHT_HASH:
        raise ValueError('Frozen UK coefficient digest changed')
    spec = json.loads(raw)
    historical, weights = spec['singles'], spec['second_weight']
    pairs = ['+'.join(p) for p in combinations(historical, 2) if p != ('compact_0.001', 'depth_corrected')]
    if (spec['protocol'] != 210 or len(historical) != 97 or names[:106] != historical + ADDED
            or names[37] != 'transfer_tabicl' or any('+' in k or k.startswith('uk:') for k in names)
            or names[-1] != NOMINEE or len(weights) != 4655 or list(weights) != pairs):
        raise ValueError('Incorrect historical rivals or UK combination order')
    return weights


def mixture_order(names, weights):
    base = columns(names)
    methods = base[:-1] + ['uk:'+pair for pair in weights] + base[-1:]
    if len(set(methods)) != len(methods) or names[-1] != NOMINEE:
        raise ValueError('Repeated method or unexpected nominee')
    index = {name: i for i, name in enumerate(base[:-1])}
    pairs = []
    for pair, weight in weights.items():
        a, b = pair.split('+')
        if pair not in index or not 0 <= weight <= 1:
            raise ValueError('Bad pair or UK mixture weight')
        pairs.append((index[a], index[pair], index[b]))
    return methods, (np.array(pairs).T, np.asarray(list(weights.values())))


def expand(scores, extra):
    """Interpolate loss as an exact quadratic in w at 0, 1/2 and 1, separately per antigen."""
    (a, h, b), w = extra
    weighted = ((1-w)*(1-2*w)*scores[..., a] + 4*w*(1-w)*scores[..., h]
                + w*(2*w-1)*scores[..., b])
    return np.concatenate([scores[..., :-1], weighted, scores[..., -1:]], axis=-1)


def banks(root, report):
    auth = json.loads((root/'authorized.json').read_bytes())
    issued = json.loads((root/'issued.json').read_bytes())
    manifest = (root/'issued.sha256').read_bytes()
    if (report['protocol'] != 211 or report['nominee'] != NOMINEE or set(report['sites']) != set(SITES)
            or report['grid'] != GRID.tolist() or report['markers'] != list(TARGETS)
            or report['coefficients_sha256'] != WEIGHT_HASH or report['authorization'] != auth
            or set(auth['banks']) != set(SITES) or issued != report['issued'] or not manifest.strip()
            or issued['release'] != sha256(manifest).hexdigest()):
        raise ValueError('Wrong protocol, dual authorization or issuance')
    for line in manifest.decode().splitlines():
        digest, name = line.split('  ', 1)
        with (root/name).open('rb') as stream:
            if file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError('Issued artifact changed')
    registered = {}
    for site in SITES:
        raw = (root/f'{site}_bank.json').read_bytes()
        if sha256(raw).hexdigest() != auth['banks'][site]:
            raise ValueError('Changed bank digest')
        bank = json.loads(raw)
        roster = json.loads((root/f'{site}.json').read_bytes())
        donors = roster['donors']
        keys = sorted(donors)
        pools = [donors[key]['pool'] for key in keys]
        unique = {str(pool).strip() for pool in pools}
        saved = report['sites'][site]
        if (roster['site'] != site or bank['nominee'] != NOMINEE or bank['methods'][-1] != NOMINEE
                or any(previous['methods'] != bank['methods'] for previous in registered.values())
                or keys != sorted(bank['entries']) or keys != saved['donors'] or pools != saved['pools']
                or len(keys) < 15 or len(unique) != len(keys) or any(p.lower() in ('', 'nan', 'none') for p in unique)
                or any(not key.startswith(site+'-') for key in keys)):
            raise ValueError('Inconsistent methods, participant roster or processing groups')
        for folder in ('calibration', 'final', 'outcomes'):
            if sorted(p.stem for p in (root/folder).glob(site+'-*.npz')) != keys:
                raise ValueError('Incomplete packet inventory')
        for key in keys:
            if sha256((root/'calibration'/(key+'.npz')).read_bytes()).hexdigest() != donors[key]['calibration_sha256']:
                raise ValueError('Changed calibration packet')
        registered[site] = bank
    return registered


def lower_bound(delta):
    """Shift by support minima to avoid positive exponential arguments."""
    n, m = delta.shape
    low = delta.min(0)
    scale = delta.std(0).clip(1e-12)
    z = (delta-low)/scale
    bound = low.copy()
    for t in np.geomspace(.05, 100, 96):
        moment = np.log(np.exp(-t*z).mean(0))
        bound = np.maximum(bound, low + scale*(np.log(ALPHA/m)/n-moment)/t)
    return float(bound.min())


def verify(loss, names, expected, draws=65536, *, detailed=False):
    """Resample each paired margin directly and retain the minimum in every draw."""
    n, m = loss.shape
    if expected['serial_alpha'] != ALPHA or expected['seed'] != 211 or expected['draws'] != draws:
        raise ValueError('Incorrect family, seed or draw count')
    fixed = expected.get('every_fixed_rival', {})
    if detailed and set(fixed) != set(names[:-1]):
        raise ValueError('Incomplete fixed-rival report')
    means = loss.mean(0)
    best = int(means[:-1].argmin())
    gain = means[best]-means[-1]
    delta = loss[:, :-1]-loss[:, [-1]]
    frequency = np.random.default_rng(211).multinomial(n, [1/n]*n, draws)/n
    minima = np.full(draws, np.inf)
    for start in range(0, m-1, 32):
        block = frequency @ delta[:, start:start+32]
        minima = np.minimum(minima, block.min(1))
        if detailed:
            bounds = intervals(block)
            for j in range(block.shape[1]):
                k = start+j
                check(dict(loss=means[k], gain=means[k]-means[-1],
                           **{key: limits[j] for key, limits in bounds.items()}), fixed[names[k]])
    rival = minima + frequency @ loss[:, -1]
    total = delta.sum(0)
    omissions = [(total-row).min()/(n-1) for row in delta]
    actual = dict(donors=n, competitors=m-1, draws=draws, seed=211, winner=names[best],
                  rank=1+int((means < means[-1]).sum()), loss=means[-1], rival_loss=means[best],
                  gain=gain, percent=100*gain/means[best], **intervals(minima),
                  percent_uncertainty=intervals(100*minima/rival) if np.all(rival > 0) else None,
                  serial_alpha=ALPHA, serial_bootstrap_lower=lower_bound(delta), leave_one_gain=omissions,
                  donor_gains_vs_point_rival=delta[:, best].tolist())
    check(actual, expected)
    return actual


def site_replay(root, site, bank, saved, methods, extra):
    names = bank['methods']
    if saved['methods'] != methods or set(saved['by_marker']) != set(TARGETS):
        raise ValueError('Unexpected method or antigen roster')
    rng = np.random.default_rng(20261214211)
    # This independent reader binds the exact CDF bytes to calibration IDs and
    # outcomes, then integrates raw forecast moments and shuffled suffix sums.
    rows = [donor(root, key, bank, rng) for key in sorted(bank['entries'])]
    base, medians, shuffles, above = map(np.array, zip(*rows))
    markers = expand(base, extra)
    scores = markers.mean(1)
    arrays = dict(scores=scores, marker_scores=markers, median_errors=medians,
                  shuffle_scores=shuffles, grid_overflow=above)
    if any(v.shape != np.shape(saved[k]) for k, v in arrays.items()):
        raise ValueError('Changed score table dimensions')
    check(arrays, saved)
    labels, positions = conventional(names, methods)
    singles = np.column_stack((scores[:, :len(names)-1], scores[:, -1]))
    assignment = verify(np.c_[shuffles.mean(1), scores[:, -1]], ['random', NOMINEE], saved['assignment'])
    assignment['permutation_p'] = float((1+(shuffles.mean(0) <= scores[:, -1].mean()).sum())/1001)
    check(assignment, saved['assignment'])
    return dict(primary=verify(scores, methods, saved['primary'], detailed=True),
                unweighted=verify(base.mean(1), columns(names), saved['unweighted']),
                single=verify(singles, names, saved['single']),
                conventional=verify(scores[:, positions], labels, saved['conventional']),
                median_singles=verify(medians, names, saved['median_singles'], detailed=True),
                by_marker={t: verify(markers[:, j], methods, saved['by_marker'][t], 8192)
                           for j, t in enumerate(TARGETS)}, assignment=assignment,
                max_absolute_deltas={k: float(np.abs(a-saved[k]).max()) for k, a in arrays.items()},
                grid_overflow_by_marker=above.sum(0).tolist(),
                bank_sha256=sha256((root/f'{site}_bank.json').read_bytes()).hexdigest())


def replay(root, report):
    registered = banks(root, report)
    names = registered[SITES[0]]['methods']
    methods, extra = mixture_order(names, coefficients(names))
    sites = {}
    for site, bank in registered.items():
        sites[site] = site_replay(root, site, bank, report['sites'][site], methods, extra)
        print(site, 'verified all participant scores and paired intervals', flush=True)
    return dict(protocol=211, nominee=NOMINEE, coefficients_sha256=WEIGHT_HASH, sites=sites)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('score_gz', type=Path)
    parser.add_argument('audit_json', type=Path)
    args = parser.parse_args()
    payload = args.score_gz.read_bytes()
    audit = replay(args.root, json.loads(gzip.decompress(payload)))
    audit['score_sha256'] = sha256(payload).hexdigest()
    encoded = json.dumps(audit, indent=2, allow_nan=False)+'\n'
    if args.audit_json.exists():
        if args.audit_json.read_text() != encoded:
            raise ValueError('Existing verification report differs')
    else:
        with args.audit_json.open('x') as stream:
            stream.write(encoded)
