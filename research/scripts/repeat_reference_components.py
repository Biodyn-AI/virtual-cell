"""Split the 16-versus-128 reference cost into average and centered CDF residuals."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.repeat_panel_holdout import digest
from scripts.repeat_reduced_budget import SHARED
from scripts.repeat_residual_diagnosis import components
from scripts.repeat_short_packets import calibration, compare, signed, stage
from scripts.repeat_sparse_score import GRID, TARGETS, participants, read_panel, settings


def load(folder, path):
    replay = json.loads((folder / 'replay.json').read_bytes())
    auth = json.loads((folder / 'authorized.json').read_bytes())
    protocol = replay['protocol']
    sites, nominee, _ = settings(214 if protocol == 218 else protocol)
    if protocol == 218:
        nominee = 'adaptive16'
    sha = digest(path)
    if (replay['score_sha256'] != sha or replay['nominee'] != nominee
            or set(replay['sites']) != set(sites) or set(auth['banks']) != set(sites)):
        raise ValueError('Different score release or replay')
    banks = {}
    for site, row in replay['sites'].items():
        file = folder / (site + '_bank.json')
        if (row['score_sha256'] != sha or row['bank_sha256'] != auth['banks'][site]
                or digest(file) != row['bank_sha256']):
            raise ValueError('Changed bank or replay')
        bank = json.loads(file.read_bytes())
        if bank['nominee'] != nominee or bank['methods'][-1] != nominee:
            raise ValueError('Unexpected nominee')
        banks[site] = bank
    with gzip.open(path) as raw:
        report = json.load(raw)
    if (report['protocol'] != protocol or report['nominee'] != nominee or report['authorization'] != auth
            or report['markers'] != list(TARGETS) or report['grid'] != GRID.tolist()
            or report['primary_sites'] != list(sites) or set(report['sites']) != set(sites)):
        raise ValueError('Different protocol, targets or grid')
    return report, banks, sha


def check_pair(full, short):
    """Match the ordered prefix, query IDs and visible counts, excluding overlap with all 128."""
    with np.load(full) as packet:
        if len(set(packet['reference_ids']) | set(packet['ids'])) != 896:
            raise ValueError('Overlapping or repeated cells')
    compare(short, calibration(full))


def measure(folder, bank, row, index, protocol):
    path = folder / 'calibration' / (row['donors'][index] + '.npz')
    cdf, y = read_panel(folder, path, bank, protocol=215 if protocol == 218 else protocol)
    names = [bank['nominee'], *SHARED]
    if any(field.count(k) != 1 for field in (bank['methods'], row['methods']) for k in names):
        raise ValueError('Missing or duplicated forecast')
    values = np.stack([components(cdf[bank['methods'].index(k)], y) for k in names])
    columns = [row['methods'].index(k) for k in names]
    expected = np.asarray(row['marker_scores'][index])[:, columns]
    np.testing.assert_allclose(values[:, 0].T, expected, atol=1e-11, rtol=0.)
    np.testing.assert_allclose(values[:, 0].mean(1), np.asarray(row['scores'][index])[columns],
                               atol=1e-11, rtol=0.)
    return values, y


def summarize(full, short, weights):
    """Use one 128-reference total per draw for both additive cost components."""
    summary = {}
    for j, marker in enumerate(('all', *TARGETS)):
        before, after = [arm.mean(2) if j == 0 else arm[:, :, j - 1] for arm in (full, short)]
        delta = after - before
        np.testing.assert_allclose(delta[:, 0], delta[:, 1:].sum(1), atol=2e-12, rtol=0.)
        base = before[:, 0]
        denominator = weights @ base
        summary[marker] = {}
        for label, change in zip(('total', 'shift', 'centered'), delta.T, strict=True):
            pct = float(100 * change.sum() / base.sum()) if base.sum() else None
            bounds = None
            if denominator.min() > 0:
                sampled = 100 * (weights @ change) / denominator
                bounds = np.quantile(sampled, [.0125, .9875]).tolist()
            summary[marker][label] = dict(cost_percent=pct, interval97_5=bounds,
                                          mean_difference=float(change.mean()), increased=int((change > 0).sum()))
    return summary


def evaluate(parent, root, full_scores, short_scores, draws=65536):
    full, first, full_sha = load(parent, full_scores)
    short, second, short_sha = load(root, short_scores)
    old, new = full['protocol'], short['protocol']
    if ((old, new) not in ((213, 215), (214, 218)) or short['secondary_to'] != old
            or short['reference_cells'] != 16 or full.get('reference_cells', 128) != 128):
        raise ValueError('Unmatched reference budgets')
    designs = [stage(folder, 'design') for folder in (parent, root)]
    for name in ('weights/stable.pt', 'weights/spectrum.pt'):
        for folder in (parent, root):
            signed(folder, name, *designs)
    scored = stage(parent, 'scored')
    output = dict(protocol=new, secondary_to=old, seed=new, draws=draws, markers=list(TARGETS),
                  nominees=[full['nominee'], short['nominee']], donors={}, sites={},
                  score_sha256={str(old): full_sha, str(new): short_sha})
    for site in full['primary_sites']:
        a, b = full['sites'][site], short['sites'][site]
        if a['donors'] != b['donors'] or a['pools'] != b['pools']:
            raise ValueError('Different participants or groups')
        for folder, bank in ((parent, first[site]), (root, second[site])):
            files, pools = participants(folder, site, bank['entries'])
            if [p.stem for p in files] != a['donors'] or pools != a['pools']:
                raise ValueError('Different bank roster')
        pairs = []
        for i, key in enumerate(a['donors']):
            name = key + '.npz'
            check_pair(parent / 'calibration' / name, root / 'calibration' / name)
            signed(parent, 'outcomes/' + name, scored)
            baseline, expected = measure(parent, first[site], a, i, old)
            reduced, observed = measure(root, second[site], b, i, new)
            if expected.dtype != observed.dtype or not np.array_equal(expected, observed):
                raise ValueError('Changed query measurements')
            pairs.append((baseline, reduced))
        n = len(pairs)
        weights = np.random.default_rng(new).multinomial(n, [1/n] * n, draws)
        paired = np.asarray(pairs)
        output['donors'][site] = a['donors']
        output['sites'][site] = {label: summarize(paired[:, 0, j], paired[:, 1, j], weights)
                                 for j, label in enumerate(('nominees', *SHARED))}
    return output


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('parent', 'root', 'full_scores', 'short_scores', 'output'):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    report = evaluate(args.parent, args.root, args.full_scores, args.short_scores)
    raw = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if not args.output.exists():
        with args.output.open('x') as out:
            out.write(raw)
    elif args.output.read_text() != raw:
        raise ValueError('Changed component report')
