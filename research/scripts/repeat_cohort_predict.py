"""Predict six antibody ranks for one laboratory's ordered bank of paired specimens."""
import argparse
from copy import deepcopy
from hashlib import sha256
import io
from pathlib import Path

import numpy as np
import torch

from scripts import repeat_review_predict as review
from scripts.repeat_percentile_cohort import correct
from scripts.repeat_percentile_cohort_controls import features
from scripts.repeat_percentile_site_training import adapt, combine


def load(directory):
    """Load the ten original networks and the two historical rank initializations."""
    original = review.load(directory)
    parents = []
    for i in range(2):
        path = Path(directory)/f'rank_{i}.pt'
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != path.with_suffix('.sha256').read_text().strip():
            raise ValueError('Different rank model checksum')
        parent = deepcopy(original['observed', i])
        state = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
        parent.load_state_dict(state, strict=True)
        if any(not torch.isfinite(p).all() for p in parent.parameters()):
            raise ValueError('Nonfinite rank model parameter')
        parents.append(parent.eval())
    return original, tuple(parents)


def _adapted(parents, x, y):
    fitted = {'rank': [], 'count': []}
    for parent, seed in zip(parents, (498031, 498057), strict=True):
        states = adapt(parent, x, y, seed)
        for key in fitted:
            model = deepcopy(parent)
            model.load_state_dict(states[key], strict=True)
            fitted[key].append(model.eval())
    return fitted


def _pair(models, reference, query):
    cdfs = [review.sparse(model, reference, query) for model in models]
    return torch.stack(cdfs).double().mean(0).numpy()


def _prior(original, x, q, reference, query):
    """Recreate the reference folds and the historical averaging order."""
    def direct(visible):
        cells = torch.tensor(visible, dtype=torch.float32)[None]
        estimates = [original['mixed', i](cells)[0][0] for i in range(2)]
        return torch.stack(estimates).double().mean(0).numpy()

    def distribution(ref, visible):
        heads = ('observed', 'distilled', 'continued', 'contextual')
        return np.mean([_pair([original[k, i] for i in range(2)], ref, visible) for k in heads], axis=0)

    known, omitted = (np.stack(group) for group in zip(*review.folds(), strict=True))
    cv = distribution(reference[known], reference[omitted, :7]).reshape(128, 6, 64)
    forecast = distribution(reference[None], query[None])[0]
    count = np.vstack([review.count_ranks(cv), review.count_ranks(forecast)])
    return count, .75*count + .25*np.vstack([direct(x), direct(q)])


@torch.inference_mode()
def _forecast(original, fitted, validated):
    visible, counts, priors, labels, output = [], [], [], [], []
    for x, y, q, ids, keep in validated:
        q = q[keep]
        ref = torch.tensor(np.column_stack([np.insert(x, 4, 0, axis=1), y]), dtype=torch.float32)
        query = torch.tensor(np.insert(q, 4, 0, axis=1), dtype=torch.float32)
        count, initial = _prior(original, x, q, ref, query)
        visible.append(features(x, q))
        counts.append(count)
        priors.append(initial)
        labels.append(y)
        row = dict(ids=ids[keep], excluded_ids=ids[~keep], markers=np.array(review.TARGETS))
        for key, pair in fitted.items():
            row['site_'+key] = review.count_ranks(_pair(pair, ref[None], query[None])[0])
        output.append(row)
    predictions, _ = correct(visible, counts, priors, labels)
    for row, joint in zip(output, predictions['cohort_joint'], strict=True):
        row['cohort_joint'] = joint
        row['site_mix'] = combine(joint, row['site_rank'], row['site_count'])
    return output


def predict(models, packets):
    """Fit on 128 paired rows per person. Adapted weights live for this call only."""
    validated = [review._validate(p) for p in packets]
    # Barcodes are local to each specimen. Reject a duplicated whole packet
    # without requiring different participants to have disjoint local names.
    fields = ('reference_ids', 'ids', 'x', 'y', 'query')
    distinct = {tuple(p[k].tobytes() for k in fields) for p in packets}
    if len(validated) < 2 or len(distinct) != len(validated):
        raise ValueError('Require at least two distinct specimen packets')
    original, parents = models
    x, y = (np.stack([row[i] for row in validated]).astype(np.int64, copy=False) for i in (0, 1))
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
            fitted = _adapted(parents, x, y)
        return _forecast(original, fitted, validated)
    finally:
        torch.set_num_threads(threads)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('model', type=Path)
    cli.add_argument('output', type=Path, help='New directory for output files')
    cli.add_argument('samples', type=Path, nargs='+', help='Ordered NPZ files for one laboratory')
    args = cli.parse_args(argv)
    if (len(args.samples) < 2 or any(path.suffix.lower() != '.npz' for path in args.samples)
            or len({p.name.casefold() for p in args.samples}) != len(args.samples)):
        raise ValueError('Require at least two NPZ files with distinct basenames')
    if args.output.exists():
        raise FileExistsError(args.output)
    packets = []
    for path in args.samples:
        with np.load(path, allow_pickle=False) as archive:
            packets.append(dict(archive))
    forecasts = predict(load(args.model), packets)
    args.output.mkdir()
    for path, row in zip(args.samples, forecasts, strict=True):
        with (args.output/path.name).open('xb') as stream:
            np.savez_compressed(stream, **row)


if __name__ == '__main__':
    main()
