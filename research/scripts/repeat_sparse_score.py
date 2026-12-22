"""Score the registered sparse antibody panels after joint authorization."""

import argparse
import csv
from functools import partial
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np

from scripts.repeat_sparse_keys import SITES, TARGETS
from scripts.repeat_sparse_packets import authorize
from scripts.repeat_surface_confirmation import order, ordered_loss
from scripts.repeat_surface_evaluate import PUBLIC, verify_stage
from scripts.repeat_surface_score import GRID, envelope, median_error, permuted_scores
from scripts.repeat_surface_specialist import conventional

NOMINEE = 'sparse'
ALPHA = 0.05 / (213 * 214)
# Family 211's first 33 conventional fits and five public predictors, then CytoVI.
CONVENTIONAL = (
    'marginal',
    *(f'neighbors_{space}_{k}' for space in ('log', 'rank', 'clr') for k in (5, 15, 40)),
    *(f'ridge_{kind}_{a}' for a in (1, 25, 100) for kind in ('cdf', 'normal')),
    *(f'kernel_{width}_{a}' for width in (0.5, 1.0, 2.0) for a in (0.1, 1.0)),
    *(f'{tree}_{fit}' for tree in ('extra', 'forest') for fit in ('shared_2', 'shared_8', 'separate')),
    'transfer_neighbors_32',
    'transfer_neighbors_128',
    'transfer_forest',
    'transfer_local_forest',
    'transfer_local_neighbors',
    *PUBLIC,
    'cytovi',
)


def settings(protocol):
    if protocol == 213:
        return SITES, NOMINEE, ALPHA
    if protocol == 214:
        return ('Miami', 'Melbourne'), 'pooled', 0.05 / (214 * 215)
    if protocol == 215:
        return SITES, 'reliability', 0.05 / (215 * 216)
    raise ValueError('Unknown sparse panel protocol')


def check_names(names, *, protocol=213):
    _, nominee, _ = settings(protocol)
    if protocol == 215:
        from scripts.repeat_short_controls import COMPACT, HISTORICAL, LIMITED
        expected = [*CONVENTIONAL, *HISTORICAL, *COMPACT, *LIMITED[1:],
                    'starting_short', 'stack', 'shape', nominee]
        if len(names) != 76 or list(names) != expected:
            raise ValueError('Incorrect 16-reference comparison order')
    if (
        len(names) < 41
        or (protocol == 214 and (len(names) < 43 or 'sparse' not in names[:-1]))
        or tuple(names[:39]) != CONVENTIONAL
        or names[-1] != nominee
        or len(set(names)) != len(names)
        or any(not name.strip() or '+' in name or name.startswith(('25:', '75:', 'uk:')) for name in names)
    ):
        raise ValueError('Invalid or incomplete registered method order')


def compare(scores, methods, draws=65536, detailed=False, *, protocol=213):
    # A perfectly constant target may yield a zero-loss rival. Preserve the
    # absolute comparison and leave the corresponding relative gain undefined.
    _, _, alpha = settings(protocol)
    with np.errstate(divide='ignore', invalid='ignore'):
        stats = envelope(
            scores, methods, len(methods) - 1, draws, seed=protocol, detailed=detailed, alpha=alpha, two_sites=True
        )
    if stats['rival_loss'] == 0:
        stats['percent'] = None
    return stats


def extend(names, losses, *, protocol=213):
    """Interpolate squared losses from the two endpoints and the equal mixture."""
    _, nominee, _ = settings(protocol)
    methods = order(names)
    n = len(names) - 1
    a, b = np.triu_indices(n, 1)
    left, right = losses[..., a], losses[..., b]
    distance = 2 * (left + right) - 4 * losses[..., n:-1]
    if distance.min() < -1e-11 or not np.isfinite(losses).all():
        raise ValueError('Inconsistent midpoint losses')
    # For weight w on the first forecast, the correction is w*(1-w)*||F_a-F_b||².
    correction = (0.25 * 0.75) * np.maximum(0.0, distance)
    quarter = 0.25 * left + 0.75 * right - correction
    three_quarters = 0.75 * left + 0.25 * right - correction
    added = [tag + pair for tag in ('25:', '75:') for pair in methods[n:-1]]
    expanded = np.concatenate((losses[..., :-1], quarter, three_quarters, losses[..., -1:]), axis=-1)
    return methods[:-1] + added + [nominee], expanded


def batch_sensitivity(scores, methods, pools, draws=65536, *, protocol=213):
    """Each batch gets equal weight. Omission and resampling both drop whole batches."""
    # Miami's registered pool is the GEO series, a proxy for processing batch.
    batches = sorted(set(pools))
    if len(batches) < 2 or len(pools) != len(scores):
        raise ValueError('Need at least two recorded batches')
    groups = [scores[np.asarray(pools) == key] for key in batches]
    means = np.stack([group.mean(0) for group in groups])
    return dict(
        batches=batches,
        sizes=[len(g) for g in groups],
        unit='batch',
        caution='very few batches',
        **compare(means, methods, draws, protocol=protocol),
    )


def participants(root, site, entries):
    roster = json.loads((root / (site + '.json')).read_bytes())
    keys = sorted(entries)
    donors = roster['donors']
    if (
        roster['site'] != site
        or keys != sorted(donors)
        or roster['eligible'] != len(keys)
        or roster['initial'] < len(keys)
        or len(keys) < 15
    ):
        raise ValueError('Invalid participant roster')
    pools = [donors[key]['pool'] for key in keys]
    sources = [donors[key]['source_key'] for key in keys]
    if (
        len(set(sources)) != len(keys)
        or len(set(pools)) < 2
        or any(
            not isinstance(value, str) or value.strip().lower() in ('', 'nan', 'none')
            for value in pools + sources
        )
        or pools != [donors[key]['batch'] for key in keys]
    ):
        raise ValueError('Missing batch, inconsistent pool or repeated specimen')
    return [root / 'calibration' / (key + '.npz') for key in keys], pools


def preflight(root, *, protocol=213):
    """Verify both rosters and their frozen forecasts before reading either site's outcomes."""
    sites, _, _ = settings(protocol)
    if not __debug__ or not (root / 'issued.sha256').read_bytes().strip():
        raise ValueError('Require a nonempty issuance and active verification assertions')
    issued = verify_stage(root, 'issued')
    if issued['stage'] != 'issued':
        raise ValueError('Invalid issuance receipt')
    if protocol == 214:
        from scripts.repeat_additional_packets import authorize as authorize_pooled
        authorize_pooled(root)
    elif protocol == 215:
        from scripts.repeat_short_packets import authorize as authorize_short
        authorize_short(root)
    else:
        authorize(root)
    auth = json.loads((root / 'authorized.json').read_bytes())
    banks, rosters = {}, {}
    for site in sites:
        bank = json.loads((root / f'{site}_bank.json').read_bytes())
        check_names(bank['methods'], protocol=protocol)
        if any(other['methods'] != bank['methods'] for other in banks.values()):
            raise ValueError('Different registered competitors between sites')
        banks[site] = bank
        rosters[site] = participants(root, site, bank['entries'])
    expected = {key for bank in banks.values() for key in bank['entries']}
    for folder in ('final', 'outcomes'):
        if {path.stem for path in (root / folder).glob('*.npz') if path.is_file()} != expected:
            raise ValueError('Incorrect packet inventory')
    return issued, auth, banks, rosters


def load_forecast(root, path, bank, *, protocol=213):
    """Allow the issuer to compare a newly stored bank with the standalone predictor."""
    with np.load(path) as sample, np.load(root / 'final' / path.name) as saved:
        if protocol == 215:
            from scripts.repeat_short_controls import validate
            if sorted(sample.files) != ['ids', 'query', 'reference_ids', 'x', 'y']:
                raise ValueError('Unexpected 16-reference packet contents')
            validate(sample)
            if not sample['x'].any(1).all() or not sample['query'].any(1).all():
                raise ValueError('Ineligible reference or query')
        ids, cdf = saved['ids'], saved['cdf']
        if (
            saved['source'].item() != sha256(path.read_bytes()).hexdigest()
            or saved['names'].tolist() != bank['methods']
            or ids.shape != (768,)
            or len(set(ids)) != 768
            or not np.array_equal(ids, sample['ids'])
        ):
            raise ValueError('Mismatched calibration packet or methods')
    if (
        cdf.shape != (len(bank['methods']), 768, len(TARGETS), len(GRID) - 1)
        or cdf.dtype != np.float32
        or not (cdf.min() >= 0 and cdf.max() <= 1 and np.diff(cdf).min() >= -1e-5)
        or sha256(cdf.tobytes()).hexdigest() != bank['entries'][path.stem]
    ):
        raise ValueError('Invalid forecast distributions')
    return ids, cdf


def read_panel(root, path, bank, *, protocol=213):
    ids, cdf = load_forecast(root, path, bank, protocol=protocol)
    if sha256(cdf[-1].tobytes()).hexdigest() != bank['cli'][path.stem]:
        raise ValueError('Standalone forecast mismatch')
    with np.load(root / 'outcomes' / path.name) as observed:
        y = observed['y']
        if (
            sorted(observed.files) != ['ids', 'y']
            or not np.array_equal(ids, observed['ids'])
            or y.shape != cdf.shape[1:3]
            or y.dtype.kind not in 'ui'
            or y.min() < 0
        ):
            raise ValueError('Invalid outcome packet')
    return cdf, y


def measure(files, pools, names, read, *, draws=65536, marker_draws=8192, protocol=213):
    check_names(names, protocol=protocol)
    summarize = partial(compare, protocol=protocol)
    rng = np.random.default_rng(20261214000 + protocol)
    losses, medians, shuffles, above = [], [], [], []
    for path in files:
        cdf, y = read(path)
        losses.append([ordered_loss(cdf[:, :, j : j + 1], y[:, j : j + 1]) for j in range(len(TARGETS))])
        medians.append(median_error(cdf, y))
        shuffles.append(permuted_scores(cdf[-1], y, rng))
        above.append((y > GRID[-1]).sum(0))
        del cdf
        print(path.stem, flush=True)
    losses, medians, shuffles = map(np.asarray, (losses, medians, shuffles))
    methods, expanded = extend(names, losses, protocol=protocol)
    scores = expanded.mean(1)
    base, unweighted = order(names), losses.mean(1)
    public, reference = conventional(base, unweighted, set(CONVENTIONAL))
    if len(public) != 781:
        raise ValueError('Expected 780 conventional alternatives')
    singles = np.c_[scores[:, : len(names) - 1], scores[:, -1]]
    assignment = summarize(np.c_[shuffles.mean(1), scores[:, -1]], ['random', names[-1]], draws)
    # Count numerical ties as at least as good. The observed and shuffled losses
    # use different accumulation orders even when every cell forecast is identical.
    assignment['permutation_p'] = float(
        (1 + (shuffles.mean(0) <= scores[:, -1].mean() + 1e-12).sum()) / (1 + shuffles.shape[1])
    )
    return dict(
        donors=[p.stem for p in files],
        pools=pools,
        methods=methods,
        grid_overflow=np.asarray(above).tolist(),
        scores=scores.tolist(),
        marker_scores=expanded.tolist(),
        median_errors=medians.tolist(),
        shuffle_scores=shuffles.tolist(),
        primary=summarize(scores, methods, draws, True),
        batch=batch_sensitivity(scores, methods, pools, draws, protocol=protocol),
        unweighted=summarize(unweighted, base, draws),
        single=summarize(singles, names, draws),
        conventional=summarize(reference, public, draws),
        median_singles=summarize(medians, names, draws, True),
        assignment=assignment,
        by_marker={key: summarize(expanded[:, j], methods, marker_draws) for j, key in enumerate(TARGETS)},
    )


def report(sites, issued, auth, *, protocol=213):
    primary, nominee, _ = settings(protocol)
    return dict(
        protocol=protocol,
        nominee=nominee,
        grid=GRID.tolist(),
        markers=list(TARGETS),
        issued=issued,
        authorization=auth,
        sites=sites,
        primary_sites=list(primary),
        secondary_sites=[],
        claim_eligible_by_size=all(len(sites[k]['donors']) >= 15 for k in primary),
        **(dict(secondary_to=213, reference_cells=16) if protocol == 215 else {}),
    )


def score(root, *, protocol=213):
    issued, auth, banks, rosters = preflight(root, protocol=protocol)
    sites = {}
    for site, bank in banks.items():
        sites[site] = measure(*rosters[site], bank['methods'], lambda path: read_panel(root, path, bank, protocol=protocol),
                              protocol=protocol)
    return report(sites, issued, auth, protocol=protocol)


def summary_row(site, key, stats, *, protocol=213):
    """Keep 212's columns, including absolute intervals when relative gains are undefined."""
    row = dict(
        site=site,
        nominee=settings(protocol)[1],
        endpoint=key,
        independent_units=stats['donors'],
        competitors=stats['competitors'],
        rank=stats['rank'],
        winner=stats['winner'],
        loss=stats['loss'],
        rival_loss=stats['rival_loss'],
        gain=stats['gain'],
        gain_pct=stats['percent'],
        min_leave_one_gain=min(stats['leave_one_gain']),
        max_leave_one_gain=max(stats['leave_one_gain']),
        serial=stats['serial_bootstrap_lower'],
        alpha=stats['serial_alpha'],
        draws=stats['draws'],
        permutation_p=stats.get('permutation_p'),
    )
    relative = stats['percent_uncertainty']
    for level in ('95', '97_5', '99_375'):
        for i, bound in enumerate(('lower', 'upper')):
            row[bound + '_' + level] = stats['interval' + level][i]
            row[bound + '_pct_' + level] = relative['interval' + level][i] if relative else None
    for margin in (0, 2, 5):
        for field, label in (('gain_pct', 'point'), ('lower_pct_97_5', 'lower_97_5')):
            value = row[field]
            row[f'passes_{margin}pct_{label}'] = value > margin if value is not None else None
    row['unit'] = stats.get('unit', 'donor')
    row['caution'] = stats.get('caution', '')
    row['assignment_passes'] = None
    if key == 'assignment' and row['permutation_p'] is not None:
        row['assignment_passes'] = row['lower_97_5'] > 0 and row['permutation_p'] <= 0.025
    return row


def summary(result):
    protocol = result.get('protocol', 213)
    for site in settings(protocol)[0]:
        study = result['sites'][site]
        for key in (
            'primary',
            'batch',
            'unweighted',
            'single',
            'conventional',
            'median_singles',
            'assignment',
            *TARGETS,
        ):
            stats = study['by_marker'][key] if key in TARGETS else study[key]
            yield summary_row(site, key, stats, protocol=protocol)


def save(result, output):
    raw = json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    rows = list(summary(result))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    table = output.with_suffix('').with_suffix('.csv')
    if (output.exists() and gzip.decompress(output.read_bytes()) != raw) or (
        table.exists() and table.read_text() != buffer.getvalue()
    ):
        raise ValueError(f"Existing family {result.get('protocol', 213)} results differ")
    if not output.exists():
        output.write_bytes(gzip.compress(raw, mtime=0))
    if not table.exists():
        table.write_text(buffer.getvalue())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--protocol', type=int, choices=(213, 214, 215), default=213)
    args = parser.parse_args()
    save(score(args.root, protocol=args.protocol), args.output)
