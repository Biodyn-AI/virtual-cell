"""Score the two external cohorts at one budget after the joint release."""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np

from scripts import repeat_external_packets as packets
from scripts import repeat_sparse_score as sparse
from scripts.repeat_external_panel import SITES, TARGETS
from scripts.repeat_surface_confirmation import order, ordered_loss
from scripts.repeat_surface_score import GRID, envelope, median_error, permuted_scores
from scripts.repeat_surface_specialist import conventional


PROTOCOLS = {'full': 219, 'short': 220}


def check_names(names):
    if (len(names) <= len(sparse.CONVENTIONAL) or tuple(names[:39]) != sparse.CONVENTIONAL
            or any(not isinstance(k, str) or not k.strip() or '+' in k or k.startswith(('25:', '75:'))
                   for k in names) or len(set(names)) != len(names)):
        raise ValueError('Invalid registered method order')


def preflight(sources, root, budget, methods):
    """Verify all four banks and aligned query outcomes before scoring either site."""
    records = packets.authorize(sources, root)
    issued = json.loads((root / 'issued.json').read_bytes())
    auth = json.loads((root / 'authorized.json').read_bytes())
    banks = {}
    for label in packets.BUDGETS:
        check_names(methods[label])
        for site in SITES:
            bank = json.loads((root / label / (site + '_bank.json')).read_bytes())
            if (bank['methods'] != list(methods[label]) or bank['nominee'] != methods[label][-1]
                    or bank['entries'].keys() != records[site].keys()):
                raise ValueError('Different registered methods or participants')
            if label == budget:
                banks[site] = bank
    expected = {key for donors in records.values() for key in donors}
    for label in packets.BUDGETS:
        packets.inventory(root / label / 'outcomes', expected)
    for key in sorted(expected):
        name = key + '.npz'
        with np.load(root / 'full' / 'outcomes' / name) as observed:
            packets.compare(root / 'short' / 'outcomes' / name, observed)
    return issued, auth, banks


def compare(scores, methods, draws=65536, detailed=False, *, budget):
    protocol = PROTOCOLS[budget]
    with np.errstate(divide='ignore', invalid='ignore'):
        stats = envelope(scores, methods, len(methods)-1, draws, seed=protocol, detailed=detailed,
                         alpha=.05/(protocol*(protocol+1)), two_sites=True)
    if stats['rival_loss'] == 0:
        stats['percent'] = None
    return stats


def replication(n, groups, primary, assignment):
    """Require evidence for both predictive gain and within-person cell assignment."""
    return (n >= 15 and groups >= 2 and primary['interval97_5'][0] > 0
            and assignment['interval97_5'][0] > 0 and assignment['permutation_p'] <= .025)


def measure(files, pools, names, read, *, budget, draws=65536, marker_draws=8192):
    check_names(names)
    batches = sorted(set(pools))
    if len(files) != len(pools) or len(batches) < 2 or len(set(files)) != len(files):
        raise ValueError('Need distinct participants and at least two recorded batches')
    rng = np.random.default_rng(20261215000 + PROTOCOLS[budget])
    losses, medians, shuffles, above = [], [], [], []
    for path in files:
        cdf, y = read(path)
        losses.append([ordered_loss(cdf[:, :, j:j+1], y[:, j:j+1]) for j in range(len(TARGETS))])
        medians.append(median_error(cdf, y))
        shuffles.append(permuted_scores(cdf[-1], y, rng))
        above.append((y > GRID[-1]).sum(0))
        del cdf
        print(path.stem, flush=True)
    losses, medians, shuffles = map(np.asarray, (losses, medians, shuffles))
    # The earlier interpolation stamps its own name on the last column.
    methods, expanded = sparse.extend(names, losses, protocol=215)
    methods[-1] = names[-1]
    scores, base, unweighted = expanded.mean(1), order(names), losses.mean(1)
    public, reference = conventional(base, unweighted, set(sparse.CONVENTIONAL))
    n = len(names)-1
    if len(public) != 781 or len(set(methods)) != 1+n+3*n*(n-1)//2:
        raise ValueError('Unexpected competitor count')
    singles = np.c_[scores[:, :n], scores[:, -1]]

    def summarize(matrix, labels, detailed=False):
        return compare(matrix, labels, draws, detailed, budget=budget)

    primary = summarize(scores, methods, True)
    # Resample entire plates (CAVA) or pools (Immuno) with equal group weight.
    groups = [scores[np.asarray(pools) == key] for key in batches]
    batch = summarize(np.stack([g.mean(0) for g in groups]), methods)
    batch.update(batches=batches, sizes=[len(g) for g in groups], unit='batch', caution='very few batches')
    assignment = summarize(np.c_[shuffles.mean(1), scores[:, -1]], ['random', names[-1]])
    # Count numerical ties as at least as good under the shuffled assignment.
    ties_or_better = shuffles.mean(0) <= scores[:, -1].mean()+1e-12
    assignment['permutation_p'] = float((1+ties_or_better.sum())/(1+shuffles.shape[1]))
    return dict(
        donors=[p.stem for p in files], pools=pools, methods=methods, grid_overflow=np.asarray(above).tolist(),
        scores=scores.tolist(), marker_scores=expanded.tolist(), median_errors=medians.tolist(),
        shuffle_scores=shuffles.tolist(), primary=primary, batch=batch, unweighted=summarize(unweighted, base),
        single=summarize(singles, names), conventional=summarize(reference, public),
        median_singles=summarize(medians, names, True), assignment=assignment,
        by_marker={key: compare(expanded[:, j], methods, marker_draws, budget=budget)
                   for j, key in enumerate(TARGETS)},
        replication_eligible=replication(len(files), len(groups), primary, assignment),
        serial_passes=primary['serial_bootstrap_lower'] > 0)


def report(sites, issued, auth, budget):
    if set(sites) != set(SITES) or len({tuple(row['methods']) for row in sites.values()}) != 1:
        raise ValueError('Different methods or missing external cohort')
    return dict(protocol=PROTOCOLS[budget], budget=budget, reference_cells=packets.BUDGETS[budget],
                nominee=sites[SITES[0]]['methods'][-1], grid=GRID.tolist(), markers=list(TARGETS),
                issued=issued, authorization=auth, sites=sites, primary_sites=list(SITES), secondary_sites=[],
                claim_eligible_by_size=all(len(sites[k]['donors']) >= 15 for k in SITES),
                replication_eligible=all(sites[k]['replication_eligible'] for k in SITES),
                serial_passes=all(sites[k]['serial_passes'] for k in SITES),
                **(dict(secondary_to=219) if budget == 'short' else {}))


def run(sources, root, budget):
    from scripts.repeat_external_issue import METHODS

    if budget not in PROTOCOLS:
        raise ValueError('Expected full or short reference budget')
    issued, auth, banks = preflight(sources, root, budget, METHODS)
    folder = root / budget
    protocol = {'full': 213, 'short': 215}[budget]  # Reuse the matching calibration packet reader.
    sites = {}
    for site, bank in banks.items():
        files, pools = sparse.participants(folder, site, bank['entries'])
        sites[site] = measure(files, pools, bank['methods'],
                              lambda path: sparse.read_panel(folder, path, bank, protocol=protocol), budget=budget)
    return report(sites, issued, auth, budget)


def summary(result):
    for site in SITES:
        study = result['sites'][site]
        for key in ('primary', 'batch', 'unweighted', 'single', 'conventional',
                    'median_singles', 'assignment', *TARGETS):
            stats = study['by_marker'][key] if key in TARGETS else study[key]
            row = sparse.summary_row(site, key, stats, protocol=215)
            row.update(nominee=result['nominee'], replication_eligible=study['replication_eligible'],
                       serial_passes=study['serial_passes'])
            yield row


def save(result, output):
    raw = json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    rows = list(summary(result))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    table = output.with_suffix('').with_suffix('.csv')
    if ((output.exists() and gzip.decompress(output.read_bytes()) != raw)
            or (table.exists() and table.read_text() != buffer.getvalue())):
        raise ValueError('Existing external results differ')
    if not output.exists():
        with output.open('xb') as stream:
            stream.write(gzip.compress(raw, mtime=0))
    if not table.exists():
        with table.open('x') as stream:
            stream.write(buffer.getvalue())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sources', type=Path)
    cli.add_argument('root', type=Path)
    cli.add_argument('budget', choices=PROTOCOLS)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    save(run(args.sources, args.root, args.budget), args.output)
