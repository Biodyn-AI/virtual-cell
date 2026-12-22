"""Post-score error decomposition. Scaling uses outcomes for diagnosis only."""
import json
from pathlib import Path
import sys

import numpy as np

from scripts.score1114 import read_locked


def error_terms(y, pred):
    keep = np.isfinite(y)
    truth, p = y[keep], pred[keep]
    energy = np.mean(p * p)
    agreement = np.mean(truth * p)
    scale = max(0., agreement / energy) if energy else 0.
    return dict(mse=np.mean((p - truth)**2), power=energy, agreement=agreement,
                optimal_scale=scale, scaled_mse=np.mean((scale*p - truth)**2))


def review(work):
    folder = work / 'replication'
    reported = json.loads(Path('results/replicate1118_scores.json').read_text())
    issued = json.loads(Path('results/replicate1118_issued.json').read_text())
    panels = {}
    for line, meta in issued.items():
        y = read_locked(folder / f'{line}_held.npy', meta['held'])
        methods = {}
        for bank in range(2):
            file = folder / f'{line}_{bank}_predictions.npz'
            with read_locked(file, meta[f'forecast_{bank}']) as f:
                for key in f.files:
                    methods.setdefault(key, []).append(f[key])
        # Each bank has the same number of matched rows and the same feature mask.
        np.testing.assert_equal(np.isfinite(y), np.broadcast_to(np.isfinite(y[0, 0]), y.shape))
        for mode, target in [('other_repeat', y[::-1]), ('same_repeat', y)]:
            summary = reported[mode]['programs'][line]
            for k, values in methods.items():
                direct = np.nanmean((target - np.stack(values))**2)
                np.testing.assert_allclose(direct, summary['errors'][k], atol=1e-12, rtol=0.)
        panels[line] = {k: error_terms(y[::-1], np.stack(methods[k]))
                        for k in ('adapt_0.05', 'same_ablation', 'repeat', 'cross_2.0', 'same_2.0')}
        panels[line]['measured_repeat'] = error_terms(y[::-1], y)
    return panels


if __name__ == '__main__':
    print(json.dumps(review(Path(sys.argv[1])), indent=2, allow_nan=False))
