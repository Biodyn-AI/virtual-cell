"""Learn the fixed consensus coefficients from the two opened UK experiments."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_panel_consensus import columns, fit, models, predict, previous, MODES
from scripts.repeat_surface_confirmation import roster
from scripts.repeat_surface_fusion import fit_residual, moments
from scripts.repeat_surface_score import loss_table


HISTORY = {'Oxford':108, 'Cambridge':42}


def fold(key):
    site, _, donor = key.partition('-')
    if site not in HISTORY or not donor:
        raise ValueError('Only historical UK donors')
    return site


def diagnostics(cdf, y):
    names = [*cdf, *('+'.join(pair) for pair in combinations(cdf, 2))]
    return dict(zip(names, loss_table(np.stack(list(cdf.values())), y).tolist(), strict=True))


def read(root, path):
    with np.load(path) as panel, np.load(root/'outcomes'/path.name) as measured:
        np.testing.assert_array_equal(panel['ids'], measured['ids'])
        sample = {k:panel[k] for k in ('x','y','query','ids')}
        y = measured['y']
    field = {}
    for folder in ('depth_predictions', 'public/kumo'):
        with np.load(root/folder/path.name) as z:
            np.testing.assert_array_equal(z['ids'], sample['ids'])
            if z['source'] != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError('Incorrect historical inputs')
            if folder == 'public/kumo':
                field['kumo'] = z['cdf']
            else:
                field.update(zip(z['names'].tolist(), z['cdf'], strict=True))
    return sample, field, y


def learn(root, folder, output):
    hashes = {}
    for split in (*HISTORY, 'none'):
        for mode in MODES:
            path = folder/f'{mode}_{split}.pt'
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    stats = {k:[] for k in HISTORY}
    diagnostics_by_site = {}
    for site, n in HISTORY.items():
        nets = models(folder, site, hashes)
        files, _ = roster(root, site)
        if len(files) != n:
            raise ValueError('Incomplete training roster')
        report = []
        for path in files:
            if fold(path.stem) != site:
                raise ValueError('Mislabeled donor')
            sample, field, y = read(root, path)
            field.update(predict(nets, sample))
            base, terms = columns(field, sample['query'])
            keys, gram = moments(base, terms, y)
            stats[site].append(gram)
            field['fixed_30'] = previous(field)
            report.append(diagnostics(field, y))
            if len(report) % 10 == 0:
                print(site, len(report), flush=True)
        diagnostics_by_site[site] = {key:float(np.mean([row[key] for row in report])) for key in report[0]}
        np.savez_compressed(folder/f'{site}_calibration.npz', donors=[p.stem for p in files],
                            keys=keys, grams=stats[site])
    weights = fit(keys, stats)
    for site, rows in stats.items():
        other = next(k for k in HISTORY if k != site)
        transferred = fit_residual(keys, np.mean(stats[other], axis=0), .0002)
        for label, beta in [('fit',weights), ('opposite', transferred)]:
            residual = np.r_[list(beta.values()), -1.]
            diagnostics_by_site[site][label+'_before_projection'] = float(residual @ np.mean(rows,0) @ residual)
    spec = dict(hashes=hashes, weights=weights, observations=HISTORY, diagnostics=diagnostics_by_site)
    if output.exists():
        assert json.loads(output.read_text()) == spec
    else:
        output.write_text(json.dumps(spec, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('history', type=Path)
    cli.add_argument('weights', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    learn(args.history, args.weights, args.output)
