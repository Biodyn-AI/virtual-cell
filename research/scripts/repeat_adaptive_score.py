"""Score the four sealed family 217 forecasts after the independent family 214 replay."""
import argparse
from datetime import datetime
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.repeat_additional_keys import SITES
from scripts.repeat_minimax import costs, reconstruct
from scripts.repeat_panel_holdout import digest
from scripts.repeat_sparse_issue import checked, read
from scripts.repeat_sparse_keys import TARGETS
from scripts.repeat_sparse_replay import banks, field
from scripts.repeat_sparse_score import CONVENTIONAL
from scripts.repeat_surface_evaluate import verify_stage
from scripts.repeat_surface_score import GRID, WIDTHS, envelope, permuted_scores
from scripts.repeat_surface_specialist import conventional

NAMES = ['fixed', 'common', 'sparsity', 'adaptive']


def issuance(root, donors, authorized):
    if not __debug__:
        raise ValueError('Active manifest verification required')
    receipt = verify_stage(root, 'issued')
    expected = sorted(f'forecasts/{key}.npz' for key in donors)
    entries = [line.split('  ', 1)[1] for line in (root/'issued.sha256').read_text().splitlines()]
    actual = sorted('forecasts/'+path.name for path in (root/'forecasts').glob('*.npz'))
    utc = '%Y-%m-%dT%H:%M:%SZ'
    if (receipt['stage'] != 'issued' or actual != expected
            or sorted(key for key in entries if key.startswith('forecasts/')) != expected
            or datetime.strptime(receipt['verified_utc'], utc) > datetime.strptime(authorized, utc)):
        raise ValueError('Need the complete forecast manifest before parent authorization')
    return receipt


def lineage(replay, supplement, parent_hash):
    if (replay['protocol'] != 214 or replay['nominee'] != 'pooled'
            or replay['score_sha256'] != parent_hash or set(replay['sites']) != set(SITES)
            or any(site['score_sha256'] != parent_hash for site in replay['sites'].values())
            or supplement['protocol'] != 216 or supplement['parent'] != 214
            or supplement['parent_scores_sha256'] != parent_hash or set(supplement['sites']) != set(SITES)):
        raise ValueError('Require matching parent replay and family 216 comparisons')


def mixtures(row, saved, spec):
    # Check each donor, including the column order, against the historical weights.
    gram = reconstruct(np.asarray(row['scores']), row['methods'], spec['names'])
    expected = costs(gram, spec['deploy'])
    if np.shape(saved) != expected.shape or not np.allclose(saved, expected, rtol=0, atol=2.e-14):
        raise ValueError('Mean or minimax scores differ from registered weights')
    return np.asarray(saved)


def person(parent, root, key, pooled_hash, pooled_loss, rng):
    name = key+'.npz'
    path = parent/'calibration'/name
    ids, source = read(path)['ids'], digest(path)
    forecast = root/'forecasts'/name
    with np.load(forecast) as packet:
        if sorted(packet.files) != ['cdf', 'ids', 'names', 'source'] or packet['cdf'].dtype != np.float32:
            raise ValueError('Unexpected forecast fields or precision')
    cdf = checked(forecast, source, ids, NAMES)
    pooled = checked(parent/'standalone'/name, source, ids, ['pooled'])['pooled']
    if sha256(pooled.tobytes()).hexdigest() != pooled_hash:
        raise ValueError('Changed parent nominee')
    with np.load(parent/'outcomes'/name) as observed:
        y = observed['y']
        if (sorted(observed.files) != ['ids', 'y'] or not np.array_equal(ids, observed['ids'])
                or y.shape != (768, 6) or y.dtype.kind not in 'ui' or y.min() < 0):
            raise ValueError('Invalid query measurements')
    # Integrate the earlier nominee on exactly the labels used for the new CDFs.
    forecasts = np.stack([pooled, *cdf.values()])
    errors = forecasts.astype(float) - (y[..., None] <= GRID[:-1])
    losses = ((errors**2) @ WIDTHS).mean(1).T
    if not np.allclose(losses[:, 0], pooled_loss, rtol=0, atol=1.e-12):
        raise ValueError('Replayed pooled losses disagree with current query labels')
    return losses[:, 1:], permuted_scores(cdf['adaptive'], y, rng)


def compare(scores, methods, draws, detailed=False):
    with np.errstate(divide='ignore', invalid='ignore'):
        stats = envelope(scores, methods, len(methods)-1, draws, seed=217, detailed=detailed,
                         alpha=.05/(217*218), two_sites=True)
    if stats['rival_loss'] == 0:
        stats['percent'] = None
    return stats


def summarize(row, extra, new, shuffles, draws=65536, marker_draws=8192):
    # Family 216 has overall losses only. Keep both of its columns out of marker tests.
    old = np.asarray(row['marker_scores'])
    markers = np.concatenate((old, new), axis=2)
    marker_methods = row['methods'] + NAMES
    methods = row['methods'] + ['mean', 'minimax'] + NAMES
    scores = np.column_stack((row['scores'], extra, new.mean(1)))
    public, reference = conventional(methods, scores, set(CONVENTIONAL))
    if (len(methods) != 7322 or len(set(methods)) != 7322 or len(public) != 781
            or not np.allclose(old.mean(1), row['scores'], rtol=0, atol=2.e-14)):
        raise ValueError('Incorrect comparator set or inconsistent parent scores')
    direct = {key: compare(scores[:, [methods.index(key), -1]], [key, 'adaptive'], draws)
              for key in ['pooled', *NAMES[:-1]]}
    pools = row['pools']
    groups = sorted(set(pools))
    grouped = np.stack([scores[np.asarray(pools) == key].mean(0) for key in groups])
    batch = dict(batches=groups, sizes=[pools.count(k) for k in groups], unit='batch',
                 caution='very few batches', **compare(grouped, methods, draws))
    assignment = compare(np.c_[shuffles.mean(1), scores[:, -1]], ['random', 'adaptive'], draws)
    ties_or_better = shuffles.mean(0) <= scores[:, -1].mean() + 1.e-12
    assignment['permutation_p'] = float((1 + ties_or_better.sum()) / (1 + len(ties_or_better)))
    return dict(donors=row['donors'], pools=pools, methods=methods, scores=scores.tolist(),
                new_methods=NAMES, new_marker_scores=new.tolist(), shuffle_scores=shuffles.tolist(),
                primary=compare(scores, methods, draws, True), batch=batch, assignment=assignment,
                conventional=compare(reference, public, draws), direct=direct,
                by_marker={key: compare(markers[:, j], marker_methods, marker_draws)
                           for j, key in enumerate(TARGETS)})


def run(parent, root, archive, supplement):
    replay = json.loads((parent/'replay.json').read_bytes())
    parent_hash = digest(archive)
    with gzip.open(supplement) as stream:
        extra = json.load(stream)
    lineage(replay, extra, parent_hash)
    with gzip.open(archive) as stream:
        report = json.load(stream)
    registered = banks(parent, report, protocol=214)
    donors = [key for bank in registered.values() for key in bank['entries']]
    issued = issuance(root, donors, report['authorization']['utc'])
    fit = Path('results/repeat_minimax_fit.json')
    bound = json.loads(Path('results/repeat_minimax_recovery.json').read_bytes())
    if digest(fit) != bound['outputs_sha256'][str(fit)]:
        raise ValueError('Changed family 216 weights')
    spec = json.loads(fit.read_bytes())['214']
    sites = {}
    for site, bank in registered.items():
        row = report['sites'][site]
        if (row['methods'] != field(bank['methods'], protocol=214)[0]
                or replay['sites'][site]['bank_sha256'] != report['authorization']['banks'][site]):
            raise ValueError('Changed parent bank or comparison order')
        added = mixtures(row, extra['sites'][site]['mixtures'], spec)
        rng = np.random.default_rng(20261214217)
        packets = (person(parent, root, key, bank['cli'][key], np.asarray(loss)[:, -1], rng)
                   for key, loss in zip(row['donors'], row['marker_scores'], strict=True))
        new, shuffled = map(np.stack, zip(*packets))
        sites[site] = summarize(row, added, new, shuffled)
    return dict(protocol=217, parent=214, nominee='adaptive', markers=list(TARGETS), grid=GRID.tolist(),
                issued=issued, parent_scores_sha256=parent_hash, mixtures_sha256=digest(supplement),
                primary_sites=list(SITES), sites=sites)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('parent', 'root', 'archive', 'supplement', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report = run(args.parent, args.root, args.archive, args.supplement)
    raw = json.dumps(report, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if not args.output.exists():
        args.output.write_bytes(gzip.compress(raw, mtime=0))
    elif gzip.decompress(args.output.read_bytes()) != raw:
        raise ValueError('Prior saved adaptive scores differ')
