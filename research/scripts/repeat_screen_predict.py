"""Select cells for review by marker from a single specimen with six visible counts."""
import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_percentile_decile import membership
from scripts.repeat_percentile_learning import Network
from scripts.repeat_percentile_screen import screen_score


INPUTS = ('CD3', 'CD25', 'CD27', 'CD45RO', 'CD127', 'CD279')
TARGETS = ('CD4', 'CD8', 'CD14', 'CD19', 'CD56', 'CD45RA')


def load(folder):
    path = Path(folder)/'weights.pt'
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != path.with_suffix('.sha256').read_text().strip():
        raise ValueError('Different weights SHA-256')
    models = []
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        for state in torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True):
            model = Network('ordinal').float()
            model.load_state_dict(state, strict=True)
            if any(not p.isfinite().all() for p in model.parameters()):
                raise ValueError('Invalid weights')
            models.append(model.eval())
    if len(models) != 2:
        raise ValueError('Expected both neural networks')
    return models


@torch.inference_mode()
def predict(models, counts):
    """Allocate exactly 10% per marker, splitting the last tied group if needed."""
    x = np.asarray(counts)
    if (len(models) != 2 or x.ndim != 2 or x.shape[1] != 6 or len(x) < 2
            or x.dtype.kind not in 'ui' or x.min() < 0 or not x.any(1).all()):
        raise ValueError('Expected two models and positive-total cells with six raw counts each')
    cells = torch.tensor(x.copy() if min(x.strides) < 0 else x, dtype=torch.float32, device='cpu')[None]
    probabilities = [screen_score(model(cells)[1][0]) for model in models]
    scores = torch.stack(probabilities).double().mean(0).numpy()
    return scores, membership(scores.T).T


def run(folder, source, output):
    if output.exists():
        raise FileExistsError(output)
    with np.load(source, allow_pickle=False) as sample:
        if sample['markers'].tolist() != list(INPUTS):
            raise ValueError(f'Expected counts in order {INPUTS}')
        x, ids = sample['counts'], sample['ids']
        if (ids.ndim != 1 or ids.dtype.kind not in 'iuUS'
                or ids.shape != x.shape[:1] or len(np.unique(ids)) != len(ids)):
            raise ValueError('Expected one unique integer or string ID per cell')
    scores, weights = predict(load(folder), x)
    with output.open('xb') as f:
        np.savez_compressed(f, ids=ids, markers=TARGETS, tail_scores=scores, review_weights=weights)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('source', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    run(args.folder, args.source, args.output)
