"""Family 218. Score the two 16-reference panels after joint authorization."""
import argparse
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np

from scripts import repeat_sparse_score as sparse
from scripts.repeat_additional_keys import SITES, TARGETS
from scripts.repeat_surface_confirmation import order, ordered_loss
from scripts.repeat_surface_evaluate import verify_stage
from scripts.repeat_surface_score import GRID, envelope, median_error, permuted_scores
from scripts.repeat_surface_specialist import conventional

SIZES = {'Miami': 18, 'Melbourne': 30}
NOMINEE = 'adaptive16'
ALPHA = .05/(218*219)


def check_names(names):
    sparse.check_names(names[:76], protocol=215)
    if list(names[76:]) != ['fixed16', 'marker16', 'sparsity16', NOMINEE]:
        raise ValueError('Incorrect reduced panel comparison order')


def preflight(root):
    from scripts.repeat_reduced_packets import authorize
    if not __debug__ or not (root/'issued.sha256').read_bytes().strip():
        raise ValueError('Require a nonempty issuance and active verification assertions')
    authorize(root)
    issued = verify_stage(root, 'issued')
    if issued['stage'] != 'issued':
        raise ValueError('Invalid issuance receipt')
    banks, rosters = {}, {}
    for site in SITES:
        bank = json.loads((root/f'{site}_bank.json').read_bytes())
        check_names(bank['methods'])
        if bank['nominee'] != NOMINEE or len(bank['entries']) != SIZES[site]:
            raise ValueError('Incorrect nominee or cohort size')
        banks[site] = bank
        rosters[site] = sparse.participants(root, site, bank['entries'])
    expected = {key for bank in banks.values() for key in bank['entries']}
    for folder in ('final', 'outcomes'):
        if {p.stem for p in (root/folder).glob('*.npz') if p.is_file()} != expected:
            raise ValueError('Incorrect packet inventory')
    return issued, json.loads((root/'authorized.json').read_bytes()), banks, rosters


def compare(scores, methods, draws=65536, detailed=False):
    with np.errstate(divide='ignore', invalid='ignore'):
        stats = envelope(scores, methods, len(methods)-1, draws, seed=218, detailed=detailed,
                         alpha=ALPHA, two_sites=True)
    if stats['rival_loss'] == 0:
        stats['percent'] = None
    return stats


def measure(files, pools, names, read, *, draws=65536, marker_draws=8192):
    check_names(names)
    batches = sorted(set(pools))
    if len(batches) < 2 or len(pools) != len(files):
        raise ValueError('Need at least two recorded batches')
    rng = np.random.default_rng(20261214218)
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
    # Family 215 uses the same three mixture weights but stamps its own nominee label.
    methods, expanded = sparse.extend(names, losses, protocol=215)
    methods[-1] = NOMINEE
    scores, base, unweighted = expanded.mean(1), order(names), losses.mean(1)
    public, reference = conventional(base, unweighted, set(sparse.CONVENTIONAL))
    if len(public) != 781 or len(set(methods)) != 9323:
        raise ValueError('Unexpected competitor count')
    singles = np.c_[scores[:, :len(names)-1], scores[:, -1]]
    groups = [scores[np.asarray(pools) == key] for key in batches]
    batch = compare(np.stack([g.mean(0) for g in groups]), methods, draws)
    batch.update(batches=batches, sizes=[len(g) for g in groups], unit='batch', caution='very few batches')
    assignment = compare(np.c_[shuffles.mean(1), scores[:, -1]], ['random', NOMINEE], draws)
    # Include ties despite different accumulation orders for permuted scores.
    ties_or_better = shuffles.mean(0) <= scores[:, -1].mean()+1e-12
    assignment['permutation_p'] = float((1+ties_or_better.sum())/(1+shuffles.shape[1]))
    return dict(
        donors=[p.stem for p in files], pools=pools, methods=methods, grid_overflow=np.asarray(above).tolist(),
        scores=scores.tolist(), marker_scores=expanded.tolist(), median_errors=medians.tolist(),
        shuffle_scores=shuffles.tolist(), primary=compare(scores, methods, draws, True), batch=batch,
        unweighted=compare(unweighted, base, draws), single=compare(singles, names, draws),
        conventional=compare(reference, public, draws), median_singles=compare(medians, names, draws, True),
        assignment=assignment,
        by_marker={key: compare(expanded[:, j], methods, marker_draws) for j, key in enumerate(TARGETS)})


def report(sites, issued, auth):
    return dict(protocol=218, nominee=NOMINEE, grid=GRID.tolist(), markers=list(TARGETS),
                issued=issued, authorization=auth, sites=sites, primary_sites=list(SITES), secondary_sites=[],
                claim_eligible_by_size=all(len(sites[k]['donors']) >= 15 for k in SITES),
                secondary_to=214, reference_cells=16)


def score(root):
    issued, auth, banks, rosters = preflight(root)
    sites = {}
    for site, bank in banks.items():
        # Packet geometry and validation match family 215 exactly.
        sites[site] = measure(*rosters[site], bank['methods'],
                              lambda path: sparse.read_panel(root, path, bank, protocol=215))
    return report(sites, issued, auth)


def summary(result):
    for site in SITES:
        study = result['sites'][site]
        for key in ('primary', 'batch', 'unweighted', 'single', 'conventional',
                    'median_singles', 'assignment', *TARGETS):
            stats = study['by_marker'][key] if key in TARGETS else study[key]
            row = sparse.summary_row(site, key, stats, protocol=215)
            row['nominee'] = NOMINEE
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
        raise ValueError('Existing family 218 results differ')
    if not output.exists():
        with output.open('xb') as stream:
            stream.write(gzip.compress(raw, mtime=0))
    if not table.exists():
        with table.open('x') as stream:
            stream.write(buffer.getvalue())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    save(score(args.root), args.output)
