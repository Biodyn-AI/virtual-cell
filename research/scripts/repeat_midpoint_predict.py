"""One blood specimen with 16 paired cells and six visible query markers."""
import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
import torch

from scripts.repeat_limited_learning import Limited
from scripts.repeat_percentile_learning import Network
from scripts.repeat_percentile_sixteen import count_ranks
from scripts.repeat_pooled_learning import adapted
from scripts.repeat_sparse_distill import sparse
from scripts.repeat_surface_capture import CaptureEstimator


INPUTS = ('CD3', 'CD25', 'CD27', 'CD45RO', 'CD127', 'CD279')
TARGETS = ('CD4', 'CD8', 'CD14', 'CD19', 'CD56', 'CD45RA')


def networks():
    """Only the branches used in the fixed midpoint."""
    models = {}
    for i in range(2):
        models['mixed', i] = Network('direct').eval()
        models['direct', i] = Network('direct').eval()
        models['ordinal', i] = Network('ordinal').eval()
        models['distilled', i] = CaptureEstimator('mixture').eval()
        models['contextual', i] = adapted(CaptureEstimator('mixture')).eval()
        models['anchored', i] = Limited(CaptureEstimator('mixture'), anchored=True).eval()
    return models


def load(directory):
    path = Path(directory)/'weights.pt'
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != path.with_suffix('.sha256').read_text().strip():
        raise ValueError('Different model checksum')
    states = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        models = networks()
    if set(states) != set(models):
        raise ValueError('Incorrect model inventory')
    for key, model in models.items():
        model.float().load_state_dict(states[key], strict=True)
        if any(not torch.isfinite(v).all() for v in model.parameters()):
            raise ValueError('Nonfinite parameter')
    return models


def _validate(packet):
    if (set(packet) != {'x', 'y', 'query', 'ids', 'reference_ids', 'inputs', 'targets'}
            or packet['inputs'].tolist() != list(INPUTS) or packet['targets'].tolist() != list(TARGETS)):
        raise ValueError('Incorrect input fields or marker order')
    x, y, q, ref, ids = (packet[k] for k in ('x', 'y', 'query', 'reference_ids', 'ids'))
    if (x.shape != (16, 6) or y.shape != x.shape or q.ndim != 2 or q.shape[1] != 6 or len(q) < 2
            or any(t.dtype.kind not in 'ui' or t.min() < 0 or t.max() > 2**31-1 for t in (x, y, q))
            or ref.shape != (16,) or ids.shape != (len(q),) or ids.dtype.kind not in 'uiU'
            or ids.dtype.kind != ref.dtype.kind or len(set(ref) | set(ids)) != 16+len(q)):
        raise ValueError('Require nonnegative raw counts, 16 pairs and distinct cell identifiers')
    keep = q.any(1)
    if keep.sum() < 2:
        raise ValueError('Require at least two detectable query cells')
    return x, y, q, ids, keep


@torch.inference_mode()
def predict(models, packet):
    x, y, q, ids, keep = _validate(packet)
    cells = torch.tensor(q[keep], dtype=torch.float32)[None]

    def ranks_for(name):
        return torch.stack([models[name, i](cells)[0][0] for i in range(2)]).double().mean(0).numpy()

    rank = (ranks_for('mixed') + ranks_for('direct') + ranks_for('ordinal'))/3
    # The count models expect a zero in the former CD69 slot. All original
    # queries contribute to their visible summaries, as in the paired test.
    ref = torch.tensor(np.column_stack([np.insert(x, 4, 0, axis=1), y]), dtype=torch.float32)[None]
    query = torch.tensor(np.insert(q, 4, 0, axis=1), dtype=torch.float32)[None]

    def distribution(name):
        estimates = []
        for i in range(2):
            model = models[name, i]
            cdf = model(ref, query) if name == 'anchored' else sparse(model, ref, query)
            estimates.append(cdf[0].numpy())
        return (estimates[0]+estimates[1])/2

    contextual = distribution('contextual')
    original = (.75*distribution('anchored').astype(float) + .25*contextual).astype(np.float32)
    count = (count_ranks(original[keep]) + count_ranks(contextual[keep])
             + count_ranks(distribution('distilled')[keep]))/3
    return dict(ids=ids[keep], excluded_ids=ids[~keep], markers=np.array(TARGETS),
                predictions=(rank+count)/2)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('model', type=Path)
    cli.add_argument('sample', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    with np.load(args.sample, allow_pickle=False) as archive:
        estimates = predict(load(args.model), dict(archive))
    with args.output.open('xb') as stream:
        np.savez_compressed(stream, **estimates)
