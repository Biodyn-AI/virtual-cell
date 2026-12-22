"""Raw count errors for the frozen individual medians, alongside the original log-scale scores."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from scripts.repeat_external_replay import verify
from scripts import repeat_external_tail as tail
from scripts.repeat_panel_holdout import digest
from scripts.repeat_short_packets import signed, stage
from scripts.repeat_sparse_score import load_forecast
from scripts.repeat_surface_score import GRID, envelope


def raw_errors(cdf, y):
    """Use the first grid point reaching 0.5. Never clip a measured count."""
    if (cdf.ndim != 4 or cdf.shape[1:] != (*y.shape, len(GRID)-1) or y.ndim != 2
            or y.dtype.kind not in 'ui' or y.min() < 0
            or not (cdf.min() >= 0 and cdf.max() <= 1 and np.diff(cdf).min() >= -1e-5)):
        raise ValueError('Different cell or marker layout or invalid probabilities')
    below = cdf < .5
    index = np.count_nonzero(below, axis=-1)
    # Check that numerical reversals at 0.5 cannot change which median is chosen.
    if not np.array_equal(index, np.where(below.all(-1), len(GRID)-1, below.argmin(-1))):
        raise ValueError('Ambiguous median')
    medians = GRID[index]
    error = np.abs(medians - y.astype(float)).mean(1)
    logged = np.abs(np.log1p(medians) - np.log1p(y.astype(float))).mean((1, 2))
    return error, logged


def run(root, budget):
    folder = root / budget
    protocol = {'full': 219, 'short': 220}[budget]
    score = folder / 'scores.json.gz'
    replay = json.loads((folder / 'replay.json').read_bytes())
    sha = digest(score)
    if replay['protocol'] != protocol or replay['score_sha256'] != sha:
        raise ValueError('Require independently replayed study')
    with gzip.open(score) as stream:
        saved = json.load(stream)
    issued, targets = stage(root, 'issued'), stage(root, 'targets')
    sites = {}
    for site, study in saved['sites'].items():
        bank = json.loads(signed(root, f'{budget}/{site}_bank.json', issued).read_bytes())
        names = bank['methods']
        rows, corrected, excess, changed = [], [], [], []
        for i, person in enumerate(study['donors']):
            name = person + '.npz'
            source = signed(root, f'{budget}/calibration/{name}', issued)
            signed(root, f'{budget}/final/{name}', issued)
            ids, cdf = load_forecast(folder, source, bank, protocol=213 if budget == 'full' else 215)
            with np.load(signed(root, f'{budget}/outcomes/{name}', targets)) as observed, np.load(source) as sample:
                if not np.array_equal(ids, observed['ids']):
                    raise ValueError('Mismatched cells')
                base, adjusted = tail.medians(cdf, sample['y'])
                truth = observed['y']
                raw, logged = raw_errors(cdf, truth)
                checked, unavoidable = tail.decompose(base, truth)
                np.testing.assert_array_equal(raw, checked)
                corrected.append(np.abs(adjusted-truth.astype(float)).mean(1))
                excess.append(unavoidable)
                changed.append(np.count_nonzero(adjusted[-1] != base[-1], axis=0))
            np.testing.assert_allclose(logged, study['median_errors'][i], rtol=0., atol=2e-12)
            rows.append(raw)
            del cdf
        errors = np.stack(rows)
        scores = errors.mean(-1)
        stats = envelope(scores, names, len(names)-1, seed=protocol, detailed=True,
                         alpha=.05/(protocol*(protocol+1)), two_sites=True)
        verify(scores, names, stats, 65536, protocol, detailed=True)
        adjusted = np.stack(corrected)
        sites[site] = dict(donors=study['donors'], methods=names, errors=errors.tolist(), comparison=stats,
                           excess=np.stack(excess).tolist(), changed=np.stack(changed).tolist(),
                           extended_errors=adjusted.tolist(),
                           tail=tail.compare(scores, adjusted.mean(-1), names, protocol))
    return dict(supplementary=True, protocol=protocol, score_sha256=sha, markers=saved['markers'], sites=sites)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('budget', choices=('full', 'short'))
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    payload = json.dumps(run(args.root, args.budget), allow_nan=False, separators=(',', ':'))
    with args.output.open('x') as out:
        out.write(payload + '\n')
