"""Independently recompute family 218 scores and paired intervals from the authorized banks."""
import argparse
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np

from scripts.repeat_additional_keys import TARGETS
from scripts.repeat_panel_replay import GRID, columns, conventional, grouped, intervals
from scripts.repeat_reserve_replay import expand
from scripts.repeat_sparse_replay import SHORT, donor
from scripts.repeat_surface_replay import check

SIZES = {'Miami': 18, 'Melbourne': 30}
ALPHA = .05/(218*219)
HEADER = dict(protocol=218, nominee='adaptive16', primary_sites=list(SIZES), secondary_sites=[],
              claim_eligible_by_size=True, secondary_to=214, reference_cells=16)


def field(names):
    if names != SHORT + ['fixed16', 'marker16', 'sparsity16', 'adaptive16']:
        raise ValueError('Incorrect individual models')
    base = columns(names)
    left, right = np.triu_indices(79, 1)
    pairs = base[79:-1]
    methods = base[:-1] + [w+pair for w in ('25:', '75:') for pair in pairs] + base[-1:]
    # Interpolate in the second forecast's weight. The label specifies the first.
    half = 79 + np.arange(len(left))
    return methods, (np.tile([left, half, right], 2), np.repeat([.75, .25], len(left)))


def banks(root, report):
    from scripts.repeat_reduced_packets import authorize
    authorize(root)
    auth = json.loads((root/'authorized.json').read_bytes())
    issued = json.loads((root/'issued.json').read_bytes())
    manifest = (root/'issued.sha256').read_bytes()
    header = dict(**HEADER, grid=GRID.tolist(), markers=list(TARGETS), authorization=auth, issued=issued)
    if (any(report.get(k) != v for k, v in header.items()) or set(report['sites']) != set(SIZES)
            or 'coefficients_sha256' in report or not manifest.strip() or issued['stage'] != 'issued'
            or issued['release'] != sha256(manifest).hexdigest()):
        raise ValueError('Incorrect protocol, authorization or issuance')
    for row in manifest.decode().splitlines():
        digest, name = row.split('  ', 1)
        with (root/name).open('rb') as stream:
            if file_digest(stream, 'sha256').hexdigest() != digest:
                raise ValueError('Changed issued artifact')
    registered, inventory = {}, set()
    for site, size in SIZES.items():
        raw = (root/f'{site}_bank.json').read_bytes()
        bank = json.loads(raw)
        field(bank['methods'])
        roster = json.loads((root/f'{site}.json').read_bytes())
        donors = roster['donors']
        keys = sorted(donors)
        pools = [donors[key]['batch'] for key in keys]
        sources = [donors[key]['source_key'] for key in keys]
        saved = report['sites'][site]
        if (sha256(raw).hexdigest() != auth['banks'][site] or bank['nominee'] != HEADER['nominee']
                or roster['site'] != site or roster['eligible'] != size or roster['initial'] < size
                or len(keys) != size or sorted(bank['entries']) != keys or saved['donors'] != keys
                or saved['pools'] != pools or pools != [donors[key]['pool'] for key in keys]
                or any(not isinstance(p, str) or p.strip().lower() in ('', 'nan', 'none') for p in pools+sources)
                or len(set(pools)) < 2 or len(set(sources)) != size):
            raise ValueError('Changed bank, roster or processing batches')
        registered[site] = bank
        inventory.update(keys)
    for folder in ('outcomes', 'final'):
        if {p.stem for p in (root/folder).glob('*.npz')} != inventory:
            raise ValueError('Incomplete participant packets')
    return registered


def serial(delta):
    """Shift by support minima so that all exponential arguments are nonpositive."""
    n, m = delta.shape
    scale, low = delta.std(0).clip(1e-12), delta.min(0)
    shifted = (low-delta)/scale
    lower = low.copy()
    for tilt in np.geomspace(.05, 100, 96):
        bound = np.log(ALPHA/m)/n - np.log(np.exp(tilt*shifted).mean(0))
        lower = np.maximum(lower, low + bound*scale/tilt)
    return float(lower.min())


def verify(loss, names, expected, draws, *, detailed=False):
    """Resample within-participant differences and reselect the closest rival in every draw."""
    delta = loss[:, :-1]-loss[:, [-1]]
    n, m = delta.shape
    fixed = expected.get('every_fixed_rival', {})
    if detailed and set(fixed) != set(names[:-1]):
        raise ValueError('Incomplete fixed comparisons')
    if expected['serial_alpha'] != ALPHA or expected['seed'] != 218 or expected['draws'] != draws:
        raise ValueError('Incorrect resampling parameters')
    means = loss.mean(0)
    weights = np.random.default_rng(218).multinomial(n, [1/n]*n, draws)/n
    margin = np.full(draws, np.inf)
    for start in range(0, m, 32):
        block = weights @ delta[:, start:start+32]
        margin = np.minimum(margin, block.min(1))
        if detailed:
            limits = intervals(block)
            for j in range(block.shape[1]):
                k = start+j
                check(dict(loss=means[k], gain=means[k]-means[-1],
                           **{key: values[j] for key, values in limits.items()}), fixed[names[k]])
    reference = margin + weights @ loss[:, -1]
    # Avoid cancellation when a perfect resampled competitor has zero loss.
    near_zero = np.flatnonzero(reference < 1e-12)
    for start in range(0, len(near_zero), 128):
        subset = near_zero[start:start+128]
        reference[subset] = (weights[subset] @ loss[:, :-1]).min(1)
    best = int(means[:-1].argmin())
    gain = means[best]-means[-1]
    actual = dict(donors=n, competitors=m, seed=218, draws=draws, winner=names[best],
                  rank=1+int((means < means[-1]).sum()), loss=means[-1], rival_loss=means[best],
                  gain=gain, percent=100*gain/means[best] if means[best] else None, **intervals(margin),
                  percent_uncertainty=intervals(100*margin/reference) if reference.min() > 0 else None,
                  serial_alpha=ALPHA, serial_bootstrap_lower=serial(delta),
                  leave_one_gain=[np.delete(delta, i, 0).mean(0).min() for i in range(n)],
                  donor_gains_vs_point_rival=delta[:, best].tolist())
    check(actual, expected)
    return actual


def compare(saved, names, rows, draws=65536, marker_draws=8192):
    methods, extra = field(names)
    if saved['methods'] != methods or set(saved['by_marker']) != set(TARGETS):
        raise ValueError('Wrong method or marker order')
    pools = saved['pools']
    batches = sorted(set(pools))
    info = dict(batches=batches, sizes=[pools.count(p) for p in batches],
                unit='batch', caution='very few batches')
    if any(saved['batch'][k] != v for k, v in info.items()):
        raise ValueError('Incorrect batch grouping')
    base, medians, shuffles, above = map(np.stack, zip(*rows, strict=True))
    markers = expand(base, extra)
    scores = markers.mean(1)
    arrays = dict(scores=scores, marker_scores=markers, median_errors=medians,
                  shuffle_scores=shuffles, grid_overflow=above)
    if any(v.shape != np.shape(saved[k]) for k, v in arrays.items()):
        raise ValueError('Inconsistent score dimensions')
    check(arrays, saved)
    public, indices = conventional(names, methods)
    panels = dict(primary=(scores, methods), unweighted=(base.mean(1), columns(names)),
                  single=(scores[:, [*range(len(names)-1), -1]], names),
                  conventional=(scores[:, indices], public), median_singles=(medians, names),
                  batch=(grouped(scores, pools), methods),
                  assignment=(np.c_[shuffles.mean(1), scores[:, -1]], ['random', names[-1]]))
    checks = {k: verify(*pair, saved[k], draws, detailed=k in ('primary', 'median_singles'))
              for k, pair in panels.items()}
    checks['batch'].update(info)
    p = (1 + (shuffles.mean(0) <= scores[:, -1].mean()+1e-12).sum())/1001
    checks['assignment']['permutation_p'] = float(p)
    check(checks['assignment'], saved['assignment'])
    checks['by_marker'] = {t: verify(markers[:, j], methods, saved['by_marker'][t], marker_draws)
                           for j, t in enumerate(TARGETS)}
    return dict(**checks, max_absolute_deltas={k: float(np.abs(a-saved[k]).max()) for k, a in arrays.items()},
                grid_overflow_by_marker=above.sum(0).tolist())


def replay(root, payload):
    report = json.loads(gzip.decompress(payload))
    registered = banks(root, report)
    digest = sha256(payload).hexdigest()
    sites = {}
    for site, bank in registered.items():
        saved = report['sites'][site]
        rng = np.random.default_rng(20261214218)
        # Reuse the independent 16-reference packet reader and its CDF integrals.
        rows = (donor(root, key, bank, rng, protocol=215) for key in saved['donors'])
        sites[site] = compare(saved, bank['methods'], rows)
        sites[site].update(score_sha256=digest, bank_sha256=report['authorization']['banks'][site])
        print(site, 'verified all participant scores and paired intervals', flush=True)
    return dict(**HEADER, score_sha256=digest, sites=sites)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('score_gz', type=Path)
    parser.add_argument('audit_json', type=Path)
    args = parser.parse_args()
    verified = replay(args.root, args.score_gz.read_bytes())
    encoded = json.dumps(verified, indent=2, allow_nan=False)+'\n'
    if not args.audit_json.exists():
        with args.audit_json.open('x') as stream:
            stream.write(encoded)
    elif args.audit_json.read_text() != encoded:
        raise ValueError('Existing verification report differs')
