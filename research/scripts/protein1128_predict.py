"""Estimate six within-batch protein ranks from supplied raw counts and pretrained files."""
import argparse
from pathlib import Path
import numpy as np
import torch

from scripts import protein1128_transfer as transfer
from scripts.protein1107 import MARKERS

ROOT = transfer.base.PRIOR.parent
PRIOR = ROOT / '2026-12-22-transfer-1113/protein'
WEIGHTS = ROOT / '2026-12-22-generalization-1127/protein'


def predict(models, reference, query):
    """Use one assay, optionally with a leading axis of jointly calibrated tables."""
    single = reference.ndim == 2
    if single:
        reference, query = reference[None], query[None]
    n = len(reference) if reference.ndim == 3 else 0
    if n < 1 or reference.shape != (n, 128, 11) or query.shape != (n, 768, 5):
        raise ValueError('Expected paired (128,11) and visible (768,5), optionally batched together')
    for counts in (reference, query):
        if (counts.dtype.kind not in 'ifu' or not np.isfinite(counts).all()
                or np.min(counts) < 0 or not np.equal(counts, np.floor(counts)).all()):
            raise ValueError('Provide nonnegative integer antibody counts')
    # Identical local calibration to the registered procedure. No score or label file is read.
    output = np.stack([m['fallback'] for m in transfer.forecast(models, reference, list(query))])
    return output[0] if single else output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path, help='NPZ arrays reference and query')
    parser.add_argument('output', type=Path, help='New NPY file, columns ' + ', '.join(MARKERS[5:]))
    parser.add_argument('--weights', type=Path, default=WEIGHTS)
    parser.add_argument('--prior', type=Path, default=PRIOR)
    args = parser.parse_args()
    with np.load(args.inputs, allow_pickle=False) as supplied:
        if sorted(supplied.files) != ['query', 'reference']:
            raise ValueError('Include exactly reference and query')
        models, _ = transfer.load(args.prior, args.weights)
        values = predict(models, supplied['reference'], supplied['query'])
    with args.output.open('xb') as f:
        np.save(f, values, allow_pickle=False)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
