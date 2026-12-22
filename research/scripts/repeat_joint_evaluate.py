"""Compare visible-panel co-occurrence with matched marginal training on six historical studies."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from scripts import repeat_joint_learning as learning
from scripts.repeat_pooled_fit import history
from scripts.repeat_sparse_evaluate import MODES, arrays
from scripts.repeat_sparse_score import read_panel
from scripts.repeat_surface_score import GRID, WIDTHS, envelope

ARMS = ('anchored', 'margins', 'joint')
NETS = tuple(mode + '_' + arm for mode in MODES for arm in ARMS)
METHODS = (*NETS, *ARMS)


def load(weights, folder):
    models, hashes = {}, {}
    for mode in MODES:
        for directory, name in ((weights, 'limited'), (folder, 'joint')):
            path = directory / f'{mode}_{name}.pt'
            digest = sha256(path.read_bytes()).hexdigest()
            if path.with_suffix('.sha256').read_text().split() != [digest, path.name]:
                raise ValueError('Different model checkpoint')
            hashes[path.name] = digest
            state = torch.load(path, weights_only=True, map_location='cpu')
            for key in (('anchored',) if name == 'limited' else ('margins', 'joint')):
                model = learning.anchored()
                if key != 'anchored':
                    model = learning.conditioned(model, paired=key == 'joint')
                model.load_state_dict(state[key])
                models[mode + '_' + key] = model.eval()
    return models, hashes


@torch.inference_mode()
def forecasts(models, sample):
    ref, query = arrays(sample, references=16)
    field = {key: models[key](ref, query)[0].numpy() for key in NETS}
    for key in ARMS:
        field[key] = (field['stable_' + key] + field['spectrum_' + key]) / 2
    return field


def errors(cdf, y):
    if (cdf.shape[1:] != (*y.shape, len(WIDTHS)) or cdf.min() < 0 or cdf.max() > 1
            or not np.isfinite(cdf).all() or np.diff(cdf).min() < -1e-5):
        raise ValueError('Invalid forecast or target')
    residual = np.subtract(cdf, y[..., None] <= GRID[:-1], dtype=float)
    return (np.square(residual).mean(1) @ WIDTHS)


def summarize(old, names, donors, losses, draws=16384):
    scores = losses.mean(2)
    earlier = np.asarray(old['scores'])
    if donors != old['donors'] or earlier.shape != (len(donors), len(names)):
        raise ValueError('Changed participant selection or loss table')
    # Different CPU thread counts can change the last bits of an inherited neural forecast.
    for key in ('anchored', 'stable_anchored', 'spectrum_anchored'):
        if key in names:
            np.testing.assert_allclose(scores[:, METHODS.index(key)], earlier[:, names.index(key)],
                                       atol=1e-7, rtol=0.)

    def compare(field, labels):
        return envelope(field, labels, len(labels) - 1, draws, seed=219, two_sites=True)

    joint = scores[:, METHODS.index('joint')]
    output = dict(donors=donors, marker_losses=losses.tolist(),
                  field=compare(np.column_stack((earlier, joint)), names + ['joint']))
    for key in METHODS[:-1]:
        output[key] = compare(np.column_stack((scores[:, METHODS.index(key)], joint)), [key, 'joint'])
    for key in ('stable', 'spectrum'):
        labels = [key + '_margins', key + '_joint']
        output[key + '_paired'] = compare(scores[:, [METHODS.index(k) for k in labels]], labels)
    return output


def report_file(label, recovery):
    source = Path('results') / ('repeat_' + label + '.json.gz')
    archive = json.loads((Path('results') / ('repeat_' + recovery + '_recovery.json')).read_bytes())
    digest = sha256(source.read_bytes()).hexdigest()
    if digest != archive['outputs_sha256'][str(source)]:
        raise ValueError('Different historical scores')
    with gzip.open(source) as stream:
        return json.load(stream), digest


def released(folder, report, digest):
    if json.loads((folder / 'replay.json').read_bytes())['score_sha256'] != digest:
        raise ValueError('Unverified outcome release')
    for site, row in report['sites'].items():
        raw = (folder / (site + '_bank.json')).read_bytes()
        if sha256(raw).hexdigest() != report['authorization']['banks'][site]:
            raise ValueError('Changed historical bank')
        bank = json.loads(raw)
        for key in row['donors']:
            path = folder / 'calibration' / (key + '.npz')
            forecasts, y = read_panel(folder, path, bank, protocol=215)
            del forecasts
            with np.load(path) as packet:
                yield site, key, dict(packet), y


def run(folder, short):
    models, hashes = load(short / 'weights', folder)
    prior, sources = report_file('limited_transfer', 'limited')
    recent, target = report_file('short_scores', 'short')
    report = dict(methods=METHODS, hashes=hashes, prior=sources, short=target, sites={})
    for source, packets, draws in ((recent, released(short, recent, target), 1),
                                   (prior, history(folder.parent), 8)):
        records = {site: ([], []) for site in source['sites']}
        for site, key, sample, y in packets:
            if len(sample['x']) != draws * 16 or len(sample['query']) != 768:
                raise ValueError('Changed reference or query budget')
            losses = []
            for start in range(0, draws * 16, 16):
                subset = {k: sample[k][start:start+16] for k in ('x', 'y')}
                field = forecasts(models, {**subset, 'query': sample['query']})
                losses.append(errors(np.stack(list(field.values())), y))
            donors, rows = records[site]
            donors.append(key)
            rows.append(np.mean(losses, axis=0))
            print(site, len(donors), flush=True)
        for site, (donors, rows) in records.items():
            previous = source['sites'][site]
            names = previous['methods'] if draws == 1 else source['methods']
            stats = summarize(previous, names, donors, np.asarray(rows))
            stats['reference_draws'] = draws
            report['sites'][site] = stats
            print(site, stats['field']['percent'], stats['margins']['percent'], flush=True)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('short', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    report = run(args.folder, args.short)
    with args.output.open('xb') as stream:
        stream.write(gzip.compress(json.dumps(report, allow_nan=False).encode(), mtime=0))
