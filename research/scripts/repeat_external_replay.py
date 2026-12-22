"""Audit the sealed 219 or 220 CDFs, paired intervals and two-site replication decision."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.repeat_external_packets import authorize, inventory
from scripts.repeat_panel_holdout import digest
from scripts.repeat_panel_replay import GRID, columns, conventional, grouped, intervals
from scripts.repeat_reserve_replay import expand
from scripts.repeat_sparse_keys import INPUTS, TARGETS
from scripts.repeat_sparse_replay import PREFIX, donor as integrate
from scripts.repeat_surface_replay import check


SITES = ('CAVA', 'Immuno')
PROTOCOL = {'full': 219, 'short': 220}


def field(names):
    """Expand singles and equal pairs, interpolating in the second forecast's weight."""
    if (names[:39] != PREFIX or len(names) <= 39 or len(set(names)) != len(names)
            or any('+' in k or k.startswith(('25:', '75:')) for k in names)):
        raise ValueError('Different conventional prefix or ambiguous names')
    n = len(names) - 1
    base = columns(names)
    methods = base[:-1] + [w + pair for w in ('25:', '75:') for pair in base[n:-1]] + base[-1:]
    left, right = np.triu_indices(n, 1)
    half = n + np.arange(len(left))
    return methods, (np.tile([left, half, right], 2), np.repeat([.75, .25], len(left)))


def banks(sources, root, report, budget, names):
    # This gate verifies both budgets' complete manifests and reference alignments
    # before the replay opens any outcome packet.
    records = authorize(sources, root)
    auth = json.loads((root / 'authorized.json').read_bytes())
    issued = json.loads((root / 'issued.json').read_bytes())
    header = dict(protocol=PROTOCOL[budget], budget=budget, nominee=names[-1], grid=GRID.tolist(),
                  markers=list(TARGETS), primary_sites=list(SITES), secondary_sites=[],
                  claim_eligible_by_size=True, issued=issued, authorization=auth,
                  reference_cells=128 if budget == 'full' else 16)
    if budget == 'short':
        header['secondary_to'] = 219
    if (any(report.get(k) != v for k, v in header.items()) or set(report['sites']) != set(SITES)
            or ('secondary_to' in report) != (budget == 'short') or issued['stage'] != 'issued'):
        raise ValueError('Changed protocol, reference budget or release')
    registered = {}
    for site in SITES:
        raw = (root / budget / (site + '_bank.json')).read_bytes()
        bank = json.loads(raw)
        saved = report['sites'][site]
        keys = sorted(records[site])
        pools = [records[site][k]['batch'] for k in keys]
        if (sha256(raw).hexdigest() != auth['banks'][budget][site] or bank['methods'] != names
                or bank['nominee'] != names[-1] or sorted(bank['entries']) != keys
                or saved['donors'] != keys or saved['pools'] != pools or len(keys) < 15 or len(set(pools)) < 2):
            raise ValueError('Different participants, batches, bank or method order')
        registered[site] = bank
    for other in PROTOCOL:
        inventory(root / other / 'outcomes', {k for row in records.values() for k in row})
    return registered


def donor(root, budget, key, bank, rng):
    """Check the standalone forecast and both copies of the answers before integrating."""
    folder = root / budget
    name = key + '.npz'
    source = folder / 'calibration' / name
    with np.load(source) as sample, np.load(folder / 'standalone' / name) as pred:
        if (set(sample.files) != {'x', 'y', 'query', 'reference_ids', 'ids'}
                or set(pred.files) != {'cdf', 'grid', 'inputs', 'markers', 'ids', 'source'}
                or pred['inputs'].tolist() != list(INPUTS) or pred['markers'].tolist() != list(TARGETS)
                or not np.array_equal(pred['grid'], GRID) or pred['source'].item() != digest(source)
                or not np.array_equal(pred['ids'], sample['ids'])):
            raise ValueError('Incorrect standalone prediction packet')
        cdf = pred['cdf']
        if (cdf.shape != (768, 6, 64) or cdf.dtype != np.float32
                or sha256(cdf.tobytes()).hexdigest() != bank['cli'][key]):
            raise ValueError('Standalone distribution changed')
    with np.load(folder / 'final' / name) as final:
        if set(final.files) != {'source', 'names', 'ids', 'cdf'}:
            raise ValueError('Wrong forecast bank fields')
    with np.load(root / 'full/outcomes' / name) as full, np.load(root / 'short/outcomes' / name) as short:
        if (set(full.files) != {'ids', 'y'} or set(short.files) != {'ids', 'y'}
                or any(not np.array_equal(full[k], short[k]) for k in full.files)):
            raise ValueError('Different answers or query cell IDs across budgets')
    # The independent 213/215 reader verifies bank and nominee CDF hashes,
    # integrates all singles and equal blends and computes 1,000 shuffled losses.
    return integrate(folder, key, bank, rng, protocol=213 if budget == 'full' else 215)


def serial(delta, alpha):
    """Shift by support minima to avoid large exponential arguments."""
    n, m = delta.shape
    scale, low = delta.std(0).clip(1e-12), delta.min(0)
    shifted = (low - delta) / scale
    lower = low.copy()
    for tilt in np.geomspace(.05, 100, 96):
        bound = np.log(alpha/m)/n - np.log(np.exp(tilt*shifted).mean(0))
        lower = np.maximum(lower, low + bound*scale/tilt)
    return float(lower.min())


def verify(loss, names, expected, draws, protocol, *, detailed=False):
    """Resample differences, retaining the least favorable margin in every replicate."""
    delta = loss[:, :-1] - loss[:, [-1]]
    n, m = delta.shape
    fixed = expected.get('every_fixed_rival', {})
    alpha = .05 / (protocol * (protocol + 1))
    if detailed and set(fixed) != set(names[:-1]):
        raise ValueError('Incomplete fixed comparisons')
    if expected['serial_alpha'] != alpha or expected['seed'] != protocol or expected['draws'] != draws:
        raise ValueError('Incorrect resampling parameters')
    means = loss.mean(0)
    weights = np.random.default_rng(protocol).multinomial(n, [1/n]*n, draws) / n
    margin = np.full(draws, np.inf)
    for start in range(0, m, 32):
        block = weights @ delta[:, start:start+32]
        margin = np.minimum(margin, block.min(1))
        if detailed:
            limits = intervals(block)
            for j in range(block.shape[1]):
                k = start + j
                check(dict(loss=means[k], gain=means[k]-means[-1],
                           **{key: values[j] for key, values in limits.items()}), fixed[names[k]])
    reference = margin + weights @ loss[:, -1]
    # Avoid cancellation in draws with a perfect rival.
    near_zero = np.flatnonzero(reference < 1e-12)
    for start in range(0, len(near_zero), 128):
        subset = near_zero[start:start+128]
        reference[subset] = (weights[subset] @ loss[:, :-1]).min(1)
    best = int(means[:-1].argmin())
    gain = means[best] - means[-1]
    actual = dict(donors=n, competitors=m, seed=protocol, draws=draws, winner=names[best],
                  rank=1+int((means < means[-1]).sum()), loss=means[-1], rival_loss=means[best],
                  gain=gain, percent=100*gain/means[best] if means[best] else None, **intervals(margin),
                  percent_uncertainty=intervals(100*margin/reference) if reference.min() > 0 else None,
                  serial_alpha=alpha, serial_bootstrap_lower=serial(delta, alpha),
                  leave_one_gain=((delta.sum(0)-delta).min(1)/(n-1)).tolist(),
                  donor_gains_vs_point_rival=delta[:, best].tolist())
    check(actual, expected)
    return actual


def decisions(primary, assignment, n, batches):
    eligible = (n >= 15 and batches >= 2 and primary['interval97_5'][0] > 0
                and assignment['interval97_5'][0] > 0 and assignment['permutation_p'] <= .025)
    return bool(eligible), bool(primary['serial_bootstrap_lower'] > 0)


def compare(saved, names, rows, budget, draws=65536, marker_draws=8192):
    protocol = PROTOCOL[budget]
    methods, extra = field(names)
    if saved['methods'] != methods or set(saved['by_marker']) != set(TARGETS):
        raise ValueError('Wrong method or marker order')
    pools = saved['pools']
    batches = sorted(set(pools))
    groups = dict(batches=batches, sizes=[pools.count(k) for k in batches], unit='batch', caution='very few batches')
    if any(saved['batch'][k] != v for k, v in groups.items()):
        raise ValueError('Incorrect batch grouping')
    base, medians, shuffles, above = map(np.stack, zip(*rows, strict=True))
    markers = expand(base, extra)
    arrays = dict(scores=markers.mean(1), marker_scores=markers, median_errors=medians,
                  shuffle_scores=shuffles, grid_overflow=above)
    residual = {}
    for k, actual in arrays.items():
        stored = np.asarray(saved[k])
        if actual.shape != stored.shape or not np.allclose(actual, stored, rtol=0., atol=2e-11):
            raise ValueError(f'Incorrect participant losses in {k}')
        residual[k] = float(np.abs(actual - stored).max())

    # Apply the tie rule to the independently integrated values. A difference
    # smaller than the array tolerance could still change a permutation count.
    p = float((1 + (shuffles.mean(0) <= base[:, :, -1].mean()+1e-12).sum()) / 1001)
    if saved['assignment']['permutation_p'] != p:
        raise ValueError('Incorrect assignment probability')
    # Keep archived rounding for exact ranking of duplicate methods.
    scores, markers = np.asarray(saved['scores']), np.asarray(saved['marker_scores'])
    public, indices = conventional(names, methods)
    unweighted = markers[:, :, [*range(base.shape[-1]-1), -1]].mean(1)
    panels = dict(primary=(scores, methods), unweighted=(unweighted, columns(names)),
                  single=(scores[:, [*range(len(names)-1), -1]], names),
                  conventional=(scores[:, indices], public), median_singles=(medians, names),
                  batch=(grouped(scores, pools), methods),
                  assignment=(np.c_[shuffles.mean(1), scores[:, -1]], ['random', names[-1]]))
    checks = {k: verify(*pair, saved[k], draws, protocol, detailed=k in ('primary', 'median_singles'))
              for k, pair in panels.items()}
    checks['batch'].update(groups)
    checks['assignment']['permutation_p'] = p
    checks['by_marker'] = {t: verify(markers[:, j], methods, saved['by_marker'][t], marker_draws, protocol)
                           for j, t in enumerate(TARGETS)}
    eligible, serial_passes = decisions(checks['primary'], checks['assignment'], len(scores), len(batches))
    if saved['replication_eligible'] is not eligible or saved['serial_passes'] is not serial_passes:
        raise ValueError('Incorrect laboratory decision')
    return dict(**checks, max_absolute_deltas=residual, grid_overflow_by_marker=above.sum(0).tolist(),
                replication_eligible=eligible, serial_passes=serial_passes)


def run(sources, root, budget, output):
    from scripts.repeat_external_issue import METHODS

    if not __debug__ or budget not in PROTOCOL:
        raise ValueError('Require active verification and a registered reference budget')
    with gzip.open(output) as stream:
        report = json.load(stream)
    names = list(METHODS[budget])
    registered = banks(sources, root, report, budget, names)
    sha = digest(output)
    sites = {}
    for site, bank in registered.items():
        saved = report['sites'][site]
        rng = np.random.default_rng(20261215000 + PROTOCOL[budget])
        rows = (donor(root, budget, k, bank, rng) for k in saved['donors'])
        sites[site] = compare(saved, names, rows, budget)
        sites[site].update(score_sha256=sha, bank_sha256=report['authorization']['banks'][budget][site])
    for key in ('replication_eligible', 'serial_passes'):
        if report[key] is not all(row[key] for row in sites.values()):
            raise ValueError('Incorrect joint decision')
    header = {k: report[k] for k in ('protocol', 'budget', 'nominee', 'primary_sites', 'secondary_sites',
                                     'reference_cells', 'claim_eligible_by_size', 'replication_eligible', 'serial_passes')}
    if budget == 'short':
        header['secondary_to'] = 219
    return dict(**header, score_sha256=sha, sites=sites)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sources', type=Path)
    parser.add_argument('root', type=Path)
    parser.add_argument('budget', choices=PROTOCOL)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.sources, args.root, args.budget, args.output), indent=2, allow_nan=False))
