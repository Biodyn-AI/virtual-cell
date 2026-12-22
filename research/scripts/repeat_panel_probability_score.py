"""Fit probability corrections outside each laboratory and replay its complete historical field."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts import repeat_panel_probability as model
from scripts.repeat_joint_evaluate import report_file
from scripts.repeat_panel_holdout import digest
from scripts.repeat_panel_probability import ARMS, SOURCES
from scripts.repeat_panel_risk_fit import previous
from scripts.repeat_panel_validation_score import local_folds
from scripts.repeat_short_packets import signed, stage
from scripts.repeat_sparse_issue import read
from scripts.repeat_sparse_score import extend
from scripts.repeat_surface_confirmation import ordered_loss
from scripts.repeat_surface_score import envelope

INDIVIDUALS = [*SOURCES, *ARMS]
SIZES = {'Stanford': 19, 'Berlin': 17, 'Miami': 18, 'Melbourne': 30}


def measure(cdf, y):
    raw = np.stack([ordered_loss(cdf[:, :, j:j+1], y[:, j:j+1]) for j in range(6)])
    methods, by_marker = extend(INDIVIDUALS, raw)
    methods[-1] = 'probability'
    return methods, by_marker.T


def assess(prior, names, row, draws=16384):
    scores = np.asarray(row['scores'])
    labels, arrays = [], []
    for tag, methods, earlier in prior:
        if earlier['donors'] != row['donors'] or np.shape(earlier['scores']) != (len(scores), len(methods)):
            raise ValueError('Different historical participants or score dimensions')
        labels.extend(tag + ':' + name for name in methods)
        arrays.append(earlier['scores'])
    if (len(names) != 248 or names[-1] != 'probability' or scores.shape != (len(row['donors']), len(names))
            or len(set(labels + names)) != len(labels + names)):
        raise ValueError('Different comparison order or dimensions')

    def compare(other, rivals):
        return envelope(np.column_stack((other, scores[:, -1])), [*rivals, 'probability'],
                        len(rivals), draws, seed=219, two_sites=True)

    contrasts = dict(field=compare(np.column_stack([*arrays, scores[:, :-1]]), labels + names[:-1]),
                     previous=compare(np.column_stack(arrays), labels))
    for k in INDIVIDUALS[:-1]:
        contrasts[k] = compare(scores[:, [names.index(k)]], [k])
    return contrasts


def packet(parent, issued, scored, validation, archived, earlier, key):
    """Align the signed reference folds, query forecasts and outcomes by participant and cell."""
    name = key + '.npz'
    sample = read(signed(parent, 'calibration/' + name, issued))
    signed(validation, 'local/' + name, archived)
    local = local_folds(validation, key, sample, archived['paired/' + name])
    path = signed(validation, 'forecasts/' + name, archived)
    with np.load(path) as src:
        if (earlier['forecasts'][key] != archived['forecasts/' + name]
                or not np.array_equal(src['ids'], sample['ids'])):
            raise ValueError('Different forecast file or query IDs')
        bank = dict(zip(earlier['individuals'], src['cdf'], strict=True))
        field = {k: bank[k] for k in SOURCES}
        ref = np.stack([src['shifted'], local])
    with np.load(signed(parent, 'outcomes/' + name, scored)) as target:
        y = target['y']
        if (set(target.files) != {'ids', 'y'} or not np.array_equal(target['ids'], sample['ids'])
                or y.shape != (768, 6) or y.dtype.kind not in 'ui' or y.min() < 0):
            raise ValueError('Changed query labels or IDs')
    return sample, field, ref, y


def manifest(folder, prefix, name):
    receipt = json.loads(Path(f'results/repeat_{prefix}_recovery.json').read_bytes())
    if receipt.get('stages', receipt)[name] != json.loads((folder / (name + '.json')).read_bytes()):
        raise ValueError('Different historical release')
    return stage(folder, name)


def run(folder, sparse, pooled, validation):
    prior = previous()
    risk, risk_sha = report_file('panel_risk', 'panel_risk')
    channel, channel_sha = report_file('channel_transfer', 'channel')
    earlier, validation_sha = report_file('panel_validation', 'panel_validation')
    archived = manifest(validation, 'panel_validation', 'historical')
    roster = json.loads(signed(validation, 'roster.json', archived).read_bytes())
    donors = {token for old in prior.values() for token in old['donors']}
    if ({site: len(row['donors']) for site, row in prior.items()} != SIZES or len(donors) != 84
            or earlier['forecasts'].keys() != donors
            or roster != {k + '.npz': archived['paired/' + k + '.npz'] for k in donors}
            or channel['panel_risk'] != risk_sha or earlier['panel_risk'] != risk_sha
            or earlier['channel'] != channel_sha or archived['historical/results/repeat_panel_validation.json.gz'] != validation_sha
            or [len(src['methods']) for src in (risk, channel, earlier)] != [146, 211, 211]):
        raise ValueError('Inconsistent historical cohorts, forecasts or release digests')
    sources = {}
    for prefix, root in [('sparse', sparse), ('pooled', pooled)]:
        sources[prefix] = (root, manifest(root, prefix, 'issued'), manifest(root, prefix, 'scored'))

    def inputs(site, key):
        parent = sources['sparse' if site in ('Stanford', 'Berlin') else 'pooled']
        sample, field, ref, y = packet(*parent, validation, archived, earlier, key)
        base, terms = model.design(sample['x'], sample['y'], sample['query'], field, ref)
        return sample['ids'], field, base, terms, y

    directory = folder / 'forecasts'
    directory.mkdir()
    report = dict(individuals=INDIVIDUALS, forecasts={}, sites={}, panel_risk=risk_sha,
                  channel=channel_sha, panel_validation=validation_sha)
    # First pass keeps only cross-products. The all-laboratory fit never generates a test forecast.
    records = {}
    for site, old in prior.items():
        moments = []
        for key in old['donors']:
            _, _, base, terms, y = inputs(site, key)
            names, gram = model.moments(base, terms, y)
            if report.setdefault('terms', names) != names:
                raise ValueError('Inconsistent calibration terms')
            moments.append(gram)
        records[site] = np.stack(moments)
        print(site, len(moments), 'moments', flush=True)

    for site, old in prior.items():
        fit = model.fit(report['terms'], records, omit=site)
        row = dict(donors=old['donors'], fit=fit, marker_losses=[])
        columns = [earlier['methods'].index(k) for k in SOURCES]
        for j, key in enumerate(row['donors']):
            ids, field, base, terms, y = inputs(site, key)
            cdf = np.stack([*field.values(), *(model.apply(base, terms, fit[k]) for k in ARMS)])
            methods, marker = measure(cdf, y)
            if report.setdefault('methods', methods) != methods:
                raise ValueError('Different method ordering')
            expected = np.asarray(earlier['sites'][site]['marker_losses'][j])[columns]
            np.testing.assert_allclose(marker[:len(SOURCES)], expected, atol=2e-12, rtol=0.)
            path = directory / (key + '.npz')
            np.savez_compressed(path, cdf=cdf, ids=ids)
            report['forecasts'][key] = digest(path)
            row['marker_losses'].append(marker.tolist())
        row['scores'] = np.asarray(row['marker_losses']).mean(2).tolist()
        banks = [('prior', old['methods'], old), ('risk', risk['methods'], risk['sites'][site]),
                 ('channel', channel['methods'], channel['sites'][site]),
                 ('validation', earlier['methods'], earlier['sites'][site])]
        row['contrasts'] = assess(banks, report['methods'], row)
        report['sites'][site] = row
        print(site, {k: round(v['percent'], 4) for k, v in row['contrasts'].items()}, flush=True)
    report['deploy'] = model.fit(report['terms'], records)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('folder', 'sparse', 'pooled', 'validation', 'output'):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = run(args.folder, args.sparse, args.pooled, args.validation)
    with args.output.open('xb') as stream:
        stream.write(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))
