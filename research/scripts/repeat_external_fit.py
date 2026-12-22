"""Export verified donor profiles and expert error products from four released studies."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import repeat_mentor_evaluate as mentor
from scripts import repeat_panel_history as panel
from scripts.repeat_external_match import EXPERTS, SITES, profile
from scripts.repeat_joint_evaluate import report_file
from scripts.repeat_panel_holdout import digest
from scripts.repeat_panel_probability_score import manifest
from scripts.repeat_short_packets import signed
from scripts.repeat_sparse_score import read_panel
from scripts.repeat_surface_fusion import error_gram


def forecasts(folder, archived, report, key, ids, names):
    filename = 'forecasts/' + key + '.npz'
    with np.load(signed(folder, filename, archived)) as src:
        if (report['forecasts'][key] != archived[filename] or set(src.files) != {'ids', 'cdf'}
                or not np.array_equal(src['ids'], ids)):
            raise ValueError('Different historical forecast release or query IDs')
        cdf = src['cdf']
    if cdf.shape != (len(report['individuals']), 768, 6, 64):
        raise ValueError('Different forecast dimensions')
    return cdf[[report['individuals'].index(k) for k in names]]


def short_losses(prior, row, i):
    """Recover all six losses even for the two controls stored only in pairs."""
    experts = EXPERTS['short']
    losses = np.asarray(prior['marker_scores'][i])[:, [prior['methods'].index(k) for k in experts[:9]]]
    saved = dict(zip(row['methods'], np.asarray(row['marker_losses'][i]), strict=True))
    for label, key in [('neighbor', 'neighbor_local'), ('capture', 'capture_stress')]:
        # CRPS on this grid is quadratic in the weight on hard. Evaluate at
        # zero from the three archived points at .25, .50 and .75.
        pair = 'hard+' + key
        saved[key] = 3 * saved['25:' + pair] - 3 * saved[pair] + saved['75:' + pair]
        if not np.isclose(saved[key].mean(), row[label][i][-1], atol=2e-12, rtol=0.):
            raise ValueError('Different archived aggregate loss')
    return np.column_stack([losses, *(saved[k] for k in experts[9:])])


def record(budget, x, query, cdf, y, expected):
    if x.shape != ({'short': 16, 'full': 128}[budget], 7):
        raise ValueError('Different reference budget')
    if (cdf.shape != (14, 768, 6, 64) or cdf.dtype != np.float32
            or not (cdf.min() >= 0 and cdf.max() <= 1 and np.diff(cdf).min() >= -1e-5)
            or y.shape != (768, 6) or y.dtype.kind not in 'ui' or y.min() < 0):
        raise ValueError('Invalid expert distributions or outcomes')
    gram = error_gram(cdf, y)
    if (expected.shape != (6, 14)
            or not np.allclose(gram.diagonal(axis1=1, axis2=2), expected, atol=2e-12, rtol=0.)):
        raise ValueError('Historical marker losses disagree')
    return dict(profile=profile(x, query).tolist(), gram=gram.tolist())


def study(root, budget, prefix, protocol, hashes, report, folder, archived):
    recovery = Path(f'results/repeat_{prefix}_recovery.json')
    scores = f'results/repeat_{prefix}_scores.json.gz'
    if budget == 'short':
        rows, checksums = mentor.original.load(protocol)
        if any(report['verified'][k] != v for k, v in checksums.items()):
            raise ValueError('Different historical student inputs')
        hashes.update(checksums)
        receipts = json.loads(recovery.read_bytes())['stages']
        banks, issued, scored = mentor.verify(root, protocol, rows, receipts, hashes[scores])
    else:
        parent, receipts, hashes[scores] = panel._load(prefix)
        rows = parent['sites']
        hashes[str(recovery)] = digest(recovery)
        issued, scored = (manifest(root, prefix, stage) for stage in ('issued', 'scored'))
        if json.loads(signed(root, 'replay.json', scored).read_bytes())['score_sha256'] != hashes[scores]:
            raise ValueError('Different historical outcome replay')
    for stage in ('issued', 'scored'):
        hashes[f'{root.name}/{stage}.sha256'] = receipts[stage]['release']

    experts = EXPERTS[budget]
    for site, prior in rows.items():
        row = report['sites'][site]
        donors = prior['donors']
        if (row['donors'] != donors or donors != sorted(set(donors))
                or len(donors) != SITES[site] or any(not k.startswith(site + '-') for k in donors)):
            raise ValueError('Different historical participant roster')
        records = []
        for i, key in enumerate(donors):
            filename = key + '.npz'
            path = signed(root, 'calibration/' + filename, issued)
            outcome = signed(root, 'outcomes/' + filename, scored)
            if budget == 'short':
                sample = mentor.read(path)
                signed(root, 'final/' + filename, issued)
                # Both 16-reference studies used the study 215 packet format.
                bank, y = read_panel(root, path, banks[site], protocol=215)
                original = bank[[banks[site]['methods'].index(k) for k in experts[:9]]]
                del bank
                students = forecasts(folder, archived, report, key, sample['ids'], experts[9:])
                cdf = np.concatenate([original, students])
                expected = short_losses(prior, row, i)
            else:
                sample = panel.read(path)
                with np.load(outcome) as target:
                    if set(target.files) != {'ids', 'y'} or not np.array_equal(target['ids'], sample['ids']):
                        raise ValueError('Different query outcome IDs')
                    y = target['y']
                cdf = forecasts(folder, archived, report, key, sample['ids'], experts)
                columns = [report['methods'].index(k) for k in experts]
                expected = np.asarray(row['marker_losses'][i])[columns].T
            records.append(record(budget, sample['x'], sample['query'], cdf, y, expected))
        print(site, len(records), 'verified', flush=True)
        yield site, records


def run(analyses, budget):
    if budget == 'short':
        name, label, directory = 'mentor', 'mentor_transfer', 'mentor'
        parents = [('short', 215), ('reduced', 218)]
        individuals = mentor.INDIVIDUALS
    elif budget == 'full':
        name = label = 'panel_kernel'
        directory = 'kernel'
        parents = [('sparse', 213), ('pooled', 214)]
        individuals = EXPERTS[budget]
    else:
        raise ValueError('Unknown budget')
    folder = analyses / ('2026-12-15-panel-' + directory)
    report, sha = report_file(label, name)
    archived = manifest(folder, name, 'historical')
    source = f'results/repeat_{label}.json.gz'
    recovery = Path(f'results/repeat_{name}_recovery.json')
    hashes = {source: sha, str(recovery): digest(recovery),
              folder.name + '/historical.sha256': digest(folder / 'historical.sha256')}
    donors = {k for row in report['sites'].values() for k in row['donors']}
    if (archived['historical/' + source] != sha or report['individuals'] != individuals
            or report['sites'].keys() != SITES.keys() or report['forecasts'].keys() != donors
            or len(donors) != sum(SITES.values())):
        raise ValueError('Different historical report, experts or roster')
    sites = {}
    for prefix, protocol in parents:
        day = 15 if budget == 'short' else 14
        root = analyses / f'2026-12-{day}-panel-{prefix}'
        sites.update(study(root, budget, prefix, protocol, hashes, report, folder, archived))
    if sites.keys() != SITES.keys():
        raise ValueError('Incomplete study coverage')
    return dict(budget=budget, experts=EXPERTS[budget], hashes=hashes, sites=sites)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('analyses', type=Path)
    cli.add_argument('budget', choices=['full', 'short'])
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    payload = json.dumps(run(args.analyses, args.budget), allow_nan=False)
    with args.output.open('x') as out:
        out.write(payload + '\n')
