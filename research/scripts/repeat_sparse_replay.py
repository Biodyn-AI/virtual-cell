"""Verify held sparse panel scores, their CDF and CLI seals, and paired uncertainty."""
import argparse
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np

from scripts.repeat_panel_replay import GRID, columns, conventional, intervals
from scripts.repeat_reserve_replay import expand
from scripts.repeat_sparse_keys import SITES, TARGETS
from scripts.repeat_sparse_packets import authorize
from scripts.repeat_surface_confirmation_replay import grouped, marker_losses, shuffled_scores
from scripts.repeat_surface_replay import PUBLIC, check

ALPHA = .05/(213*214)
NOMINEE = 'sparse'
PREFIX = [
    'marginal',
    *(f'neighbors_{z}_{k}' for z in ('log','rank','clr') for k in (5,15,40)),
    *(f'ridge_{z}_{a}' for a in (1,25,100) for z in ('cdf','normal')),
    *(f'kernel_{b}_{a}' for b in (.5,1.,2.) for a in (.1,1.)),
    *(f'{z}_{leaf}' for z in ('extra','forest') for leaf in ('shared_2','shared_8','separate')),
    'transfer_neighbors_32', 'transfer_neighbors_128', 'transfer_forest',
    'transfer_local_forest', 'transfer_local_neighbors', *PUBLIC, 'cytovi',
]
# Explicit independent registration keeps this replay separate from the model bank.
SHORT = PREFIX + (
    'history_forest history_recalibrated stable_direct stable_auxiliary stable_masked '
    'spectrum_direct spectrum_auxiliary spectrum_masked direct auxiliary masked small_mean '
    'stable_observed stable_distilled spectrum_observed spectrum_distilled '
    'stable_continued stable_contextual spectrum_continued spectrum_contextual '
    'stable_relative stable_anchored spectrum_relative spectrum_anchored '
    'observed distilled continued contextual relative anchored stable_limited spectrum_limited '
    'limited starting_short stack shape reliability'
).split()


def settings(protocol):
    if protocol == 213:
        return SITES, NOMINEE, ALPHA, 20261214213
    if protocol == 214:
        return ('Miami', 'Melbourne'), 'pooled', .05/(214*215), 20261214214
    if protocol == 215:
        return ('Stanford','Berlin'), 'reliability', .05/(215*216), 20261214215
    raise ValueError('Unknown sparse panel protocol')


def field(names, *, protocol=213):
    _, nominee, _, _ = settings(protocol)
    if (len(names) < 41 or names[:39] != PREFIX or names[-1] != nominee or len(set(names)) != len(names)
            or (protocol == 214 and (len(names) < 43 or 'sparse' not in names[39:-1]))
            or (protocol == 215 and names != SHORT)
            or any(not k.strip() or '+' in k or k.startswith(('25:', '75:', 'uk:')) for k in names)):
        raise ValueError('Incorrect individual models')
    n = len(names)-1
    base = columns(names)
    methods = base[:-1] + [w+pair for w in ('25:', '75:') for pair in base[n:-1]] + [nominee]
    left, right = np.triu_indices(n, 1)
    half = n + np.arange(len(left))
    # Labels specify the first weight. The quadratic interpolator takes the second.
    return methods, (np.tile([left, half, right], 2), np.repeat([.75, .25], len(left)))


def banks(root, report, *, protocol=213):
    primary, nominee, _, _ = settings(protocol)
    if protocol == 214:
        from scripts.repeat_additional_packets import authorize as authorize_pooled
        authorize_pooled(root)
    elif protocol == 215:
        from scripts.repeat_short_packets import authorize as authorize_short
        authorize_short(root)
    else:
        authorize(root)
    auth = json.loads((root/'authorized.json').read_bytes())
    issued = json.loads((root/'issued.json').read_bytes())
    manifest = (root/'issued.sha256').read_bytes()
    if (report['protocol'] != protocol or report['nominee'] != nominee or report['grid'] != GRID.tolist()
            or report['markers'] != list(TARGETS) or report['primary_sites'] != list(primary)
            or report['secondary_sites'] != [] or set(report['sites']) != set(primary)
            or (protocol == 215 and (report.get('secondary_to') != 213 or report.get('reference_cells') != 16))
            or report['claim_eligible_by_size'] is not True or 'coefficients_sha256' in report
            or report['authorization'] != auth or report['issued'] != issued or issued['stage'] != 'issued'
            or not manifest.strip()
            or issued['release'] != sha256(manifest).hexdigest()):
        raise ValueError('Incorrect protocol, authorization or issuance')
    for row in manifest.decode().splitlines():
        digest, name = row.split('  ', 1)
        with (root/name).open('rb') as stream:
            if file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError('Changed issued artifact')

    registered, inventory = {}, set()
    for site in primary:
        bank = json.loads((root/f'{site}_bank.json').read_bytes())
        roster = json.loads((root/f'{site}.json').read_bytes())
        donors = roster['donors']
        saved = report['sites'][site]
        keys = sorted(donors)
        pools = [donors[key]['batch'] for key in keys]
        sources = [donors[key]['source_key'] for key in keys]
        if (roster['initial'] < len(keys) or saved['donors'] != keys or saved['pools'] != pools
                or any(not isinstance(p, str) or p.strip().lower() in ('','nan','none') for p in pools+sources)
                or len(set(pools)) < 2 or pools != [donors[key]['pool'] for key in keys]
                or len(set(sources)) != len(keys)
                or any(old['methods'] != bank['methods'] for old in registered.values())):
            raise ValueError('Inconsistent methods, participants or processing batches')
        registered[site] = bank
        inventory.update(keys)
    for folder in ('outcomes', 'final'):
        if {p.stem for p in (root/folder).glob('*.npz')} != inventory:
            raise ValueError('Incomplete participant packets')
    return registered


def counts(values, shape):
    return values.shape == shape and values.dtype.kind in 'ui' and values.min() >= 0


def donor(root, key, bank, rng, *, protocol=213):
    name = key+'.npz'
    source = root/'calibration'/name
    n = 16 if protocol == 215 else 128
    with np.load(source) as sample:
        if protocol == 215 and sorted(sample.files) != ['ids','query','reference_ids','x','y']:
            raise ValueError('Unexpected short calibration fields')
        ids, ref = sample['ids'], sample['reference_ids']
        x, query = sample['x'], sample['query']
        if (ids.shape != (768,) or ref.shape != (n,) or len(set(ids)|set(ref)) != 768+n
                or not counts(sample['y'], (n,6)) or not counts(x, (n,7))
                or not counts(query, (768,7)) or not x.any(1).all() or not query.any(1).all()):
            raise ValueError('Invalid calibration or query')
    with np.load(root/'final'/name) as predictions:
        if (predictions['names'].tolist() != bank['methods'] or not np.array_equal(predictions['ids'], ids)
                or predictions['source'].item() != sha256(source.read_bytes()).hexdigest()):
            raise ValueError('Forecast order or calibration digest changed')
        cdf = np.ascontiguousarray(predictions['cdf'])
    if (cdf.shape != (len(bank['methods']),768,6,64) or cdf.dtype != np.float32
            or sha256(cdf).hexdigest() != bank['entries'][key] or sha256(cdf[-1]).hexdigest() != bank['cli'][key]
            or not (cdf.min() >= 0 and cdf.max() <= 1 and np.diff(cdf).min() >= -1e-5)):
        raise ValueError('Invalid CDF bank or CLI prediction')
    with np.load(root/'outcomes'/name) as observed:
        y = observed['y']
        if (sorted(observed.files) != ['ids','y'] or not counts(y, (768,6))
                or not np.array_equal(observed['ids'], ids)):
            raise ValueError('Unmatched outcome packet')
    median = GRID[(cdf < .5).sum(-1)]
    errors = np.abs(np.log1p(median)-np.log1p(y.astype(float))).mean((1,2))
    # Direct squared differences preserve exact zeros for perfect predictions.
    return marker_losses(cdf,y,GRID), errors, shuffled_scores(cdf[-1],y,GRID,rng), (y > GRID[-1]).sum(0)


def serial(delta, *, protocol=213):
    # Shift to the support minimum so the exponentials stay in [0,1].
    alpha = settings(protocol)[2]
    n,m = delta.shape
    scale, low = delta.std(0).clip(1e-12), delta.min(0)
    shifted = (low-delta)/scale
    best = low.copy()
    for tilt in np.geomspace(.05, 100, 96):
        bound = np.log(alpha/m)/n - np.log(np.exp(tilt*shifted).mean(0))
        best = np.maximum(best, low + bound*scale/tilt)
    return float(best.min())


def verify(loss, names, expected, draws, *, detailed=False, protocol=213):
    """Bootstrap paired margins, reselecting the best rival in every replicate."""
    alpha = settings(protocol)[2]
    delta = loss[:, :-1]-loss[:, [-1]]
    n,m = delta.shape
    fixed = expected.get('every_fixed_rival', {})
    if detailed and set(fixed) != set(names[:-1]):
        raise ValueError('Incomplete fixed comparisons')
    if expected['serial_alpha'] != alpha or expected['seed'] != protocol or expected['draws'] != draws:
        raise ValueError('Incorrect resampling parameters')
    mean = loss.mean(0)
    best = int(mean[:-1].argmin())
    gain = mean[best]-mean[-1]
    frequency = np.random.default_rng(protocol).multinomial(n, [1/n]*n, draws)/n
    margin = np.full(draws, np.inf)
    for start in range(0,m,32):
        block = frequency @ delta[:,start:start+32]
        margin = np.minimum(margin, block.min(1))
        if detailed:
            limits = intervals(block)
            for j in range(block.shape[1]):
                k = start+j
                check(dict(loss=mean[k], gain=mean[k]-mean[-1],
                           **{key:values[j] for key,values in limits.items()}), fixed[names[k]])
    denominator = margin + frequency @ loss[:,-1]
    # A perfect resampled rival can leave a rounding residual after subtraction.
    near_zero = np.flatnonzero(denominator < 1e-12)
    for start in range(0,len(near_zero),128):
        subset = near_zero[start:start+128]
        denominator[subset] = (frequency[subset] @ loss[:,:-1]).min(1)
    omitted = (delta.sum(0)-delta).min(1)/(n-1)
    actual = dict(donors=n, competitors=m, seed=protocol, draws=draws, winner=names[best],
                  rank=1+int((mean < mean[-1]).sum()), loss=mean[-1], rival_loss=mean[best],
                  gain=gain, percent=100*gain/mean[best] if mean[best]>0 else None, **intervals(margin),
                  percent_uncertainty=intervals(100*margin/denominator) if denominator.min()>0 else None,
                  serial_alpha=alpha, serial_bootstrap_lower=serial(delta, protocol=protocol),
                  leave_one_gain=omitted.tolist(),
                  donor_gains_vs_point_rival=delta[:,best].tolist())
    check(actual, expected)
    return actual


def compare(saved, names, methods, extra, rows, draws=65536, marker_draws=8192, *, protocol=213):
    if saved['methods'] != methods or set(saved['by_marker']) != set(TARGETS):
        raise ValueError('Wrong method or marker order')
    pools = saved['pools']
    batches = sorted(set(pools))
    info = dict(batches=batches, sizes=[pools.count(p) for p in batches],
                unit='batch', caution='very few batches')
    if any(saved['batch'][k] != v for k,v in info.items()):
        raise ValueError('Incorrect batch grouping')
    base, medians, shuffles, above = map(np.array, zip(*rows))
    markers = expand(base, extra)
    scores = markers.mean(1)
    arrays = dict(scores=scores, marker_scores=markers, median_errors=medians,
                  shuffle_scores=shuffles, grid_overflow=above)
    if any(v.shape != np.shape(saved[k]) for k,v in arrays.items()):
        raise ValueError('Inconsistent score dimensions')
    check(arrays, saved)
    public, indices = conventional(names, methods)
    panels = dict(primary=(scores, methods), unweighted=(base.mean(1), columns(names)),
                  single=(scores[:, [*range(len(names)-1), -1]], names),
                  conventional=(scores[:, indices], public), median_singles=(medians, names),
                  batch=(grouped(scores, pools), methods),
                  assignment=(np.c_[shuffles.mean(1), scores[:,-1]], ['random', settings(protocol)[1]]))
    checks = {k:verify(*pair, saved[k], draws, detailed=k in ('primary','median_singles'), protocol=protocol)
              for k,pair in panels.items()}
    checks['batch'].update(info)
    # Independent integration can round a tied permutation just above the original.
    p = (1 + (shuffles.mean(0) <= scores[:,-1].mean() + 1e-12).sum())/1001
    checks['assignment']['permutation_p'] = float(p)
    check(checks['assignment'], saved['assignment'])
    checks['by_marker'] = {t:verify(markers[:,j], methods, saved['by_marker'][t], marker_draws, protocol=protocol)
                           for j,t in enumerate(TARGETS)}
    return dict(**checks, max_absolute_deltas={k:float(np.abs(a-saved[k]).max()) for k,a in arrays.items()},
                grid_overflow_by_marker=above.sum(0).tolist())


def replay(root, payload, *, protocol=213):
    primary, nominee, _, shuffle_seed = settings(protocol)
    report = json.loads(gzip.decompress(payload))
    registered = banks(root, report, protocol=protocol)
    names = registered[primary[0]]['methods']
    methods, extra = field(names, protocol=protocol)
    digest = sha256(payload).hexdigest()
    sites = {}
    for site, bank in registered.items():
        saved = report['sites'][site]
        rng = np.random.default_rng(shuffle_seed)
        rows = (donor(root, key, bank, rng, protocol=protocol) for key in saved['donors'])
        sites[site] = compare(saved, names, methods, extra, rows, protocol=protocol)
        sites[site].update(score_sha256=digest, bank_sha256=report['authorization']['banks'][site])
        print(site, 'verified all participant scores and paired intervals', flush=True)
    return dict(protocol=protocol, nominee=nominee, score_sha256=digest, sites=sites,
                primary_sites=list(primary), secondary_sites=[], claim_eligible_by_size=True,
                **(dict(secondary_to=213, reference_cells=16) if protocol == 215 else {}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('score_gz', type=Path)
    parser.add_argument('audit_json', type=Path)
    parser.add_argument('--protocol', type=int, choices=(213, 214, 215), default=213)
    args = parser.parse_args()
    verified = replay(args.root, args.score_gz.read_bytes(), protocol=args.protocol)
    encoded = json.dumps(verified, indent=2, allow_nan=False)+'\n'
    if not args.audit_json.exists():
        with args.audit_json.open('x') as stream:
            stream.write(encoded)
    elif args.audit_json.read_text() != encoded:
        raise ValueError('Existing verification report differs')
