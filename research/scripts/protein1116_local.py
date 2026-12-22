"""Cross-fit only the paired references to estimate program-specific corrections."""
from pathlib import Path
import sys

import numpy as np
import torch

from scripts import protein1116 as base
from scripts.five_expected_rank_run import checked, read, write
from scripts.protein1107 import sha
from scripts.repeat_percentile_projection import project
from scripts.repeat_percentile_score import percentile

PIN = '0906568a01b6e6c931f7585eca920bfbe20d20ac48e16f3e9aada9fc9f13a4f7'
PLAN = '1268bd79eb5b4098f01273c40e061560bf1d37b9e7bae83bfb339ca71b51a24f'
SHIFTS = ['constant', 'ridge', 'rbf4', 'extra8', 'old1076', 'cite1076', 'all1076',
          'unadapted1076', 'source', 'local_transfer']


def split(fold, capture):
    indices = np.arange(128)
    held = indices // 32 == fold
    extra = np.random.default_rng([1116, fold, capture]).choice(indices[~held], 32, replace=False)
    return np.r_[indices[~held], extra], indices[held]


def solve(x, y):
    """Fit shared responses to estimator differences with regularized marker offsets."""
    n, markers, width = x.shape
    design = np.zeros((n, markers, (markers + 1) * width))
    design[:, :, :width] = x
    for j in range(markers):
        design[:, j, (j+1)*width:(j+2)*width] = x[:, j]
    matrix = design.reshape(n * markers, -1)
    penalty = np.diag([1.] * width + [4.] * markers * width)
    beta = np.linalg.solve(matrix.T @ matrix + penalty, matrix.T @ y.ravel())
    return beta[:width] + beta[width:].reshape(markers, width)


def offsets(methods):
    return np.stack([methods[k] - methods['corrected1116'] for k in SHIFTS], axis=2)


def calibrate(networks, fits, references, queries):
    design, residual = [], []
    for fold in range(4):
        paired, visible, truth = [], [], []
        for j, (r, q) in enumerate(zip(references, queries, strict=True)):
            keep, held = split(fold, j)
            paired.append(r[keep])
            visible.append(np.vstack([r[held, :5], q[:736]]))
            truth.append(percentile(r[held, 5:]))
        neural = base.direct(networks, np.stack(paired), visible)
        for j, ref in enumerate(paired):
            estimates = base.predict(fits, ref, visible[j], neural[:, j])
            held = {k: v[:32] - v[:32].mean(0) + .5 for k, v in estimates.items()}
            design.append(offsets(held))
            residual.append(truth[j] - held['corrected1116'])
    return solve(np.vstack(design), np.vstack(residual))


def main(out):
    checked(Path('docs/protein1116_local_plan.md'), PLAN)
    issued = read(checked(out / 'issued.json', PIN))
    checked(Path('scripts/protein1116.py'), issued['code'])
    checked(out / 'trained.json', issued['training'])
    inputs = read(checked(out / 'samples.json', issued['samples']))['audit']
    history = read(checked(base.PRIOR / 'issued.json', issued['history']))
    networks = base.old.networks(base.PRIOR, read(checked(base.PRIOR / 'trained.json', history['training'])))
    fits = base.load_fits(out)
    issued_local = {}
    with np.load(checked(out / 'visible.npz', inputs['visible.npz'])) as visible, \
            np.load(checked(out / 'predictions.npz', issued['predictions'])) as prior:
        for site in base.STUDIES:
            for draw in range(4):
                keys = [k.split('_')[0] for k in prior if k.startswith(site) and k.endswith('_' + str(draw))]
                refs = [visible[k + '_reference'][draw] for k in keys]
                queries = [visible[k + '_query'][draw] for k in keys]
                beta = calibrate(networks, fits, refs, queries)
                issued_local[f'beta_{site}_{draw}'] = beta
                for capture in keys:
                    key = f'{capture}_{draw}'
                    methods = dict(zip(issued['names'], prior[key], strict=True))
                    correction = np.einsum('nmd,md->nm', offsets(methods), beta)
                    issued_local[key] = project(methods['corrected1116'] + correction)
                print('Issued local', site, draw, flush=True)
    file = out / 'local.npz'
    with file.open('xb') as f:
        np.savez(f, **issued_local)
    write(out / 'local.json', dict(issued=PIN, plan=PLAN, code=sha(Path(__file__)), shifts=SHIFTS,
                                   local=sha(file)))


if __name__ == '__main__':
    torch.set_num_threads(1)
    main(Path(sys.argv[1]))
