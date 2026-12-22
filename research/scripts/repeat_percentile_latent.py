"""Calibrate rank errors along shared antibody axes using frozen cell representations."""
import numpy as np
import torch

from scripts.repeat_percentile_cohort import _center, _kernel, fit
from scripts.repeat_percentile_residual import folds
from scripts.repeat_percentile_score import percentile
from scripts.repeat_sparse_distill import sparse


@torch.inference_mode()
def encode(models, x, y, query):
    """Return conditional distributions and the features just before the count head."""
    if (len(models) != 2 or x.shape != (128, 6) or y.shape != x.shape or query.ndim != 2
            or query.shape[1] != 6 or len(query) < 2
            or any(t.dtype.kind not in 'ui' or t.min() < 0 for t in (x, y, query))):
        raise ValueError('Require two networks, 128 pairs and six visible query counts')
    ref = torch.tensor(np.column_stack((np.insert(x, 4, 0, axis=1), y)), dtype=torch.float32)
    visible = torch.tensor(np.insert(query, 4, 0, axis=1), dtype=torch.float32)
    known, removed = zip(*folds(), strict=True)
    reference = ref[np.stack(known)]
    withheld = ref[np.stack(removed), :7]
    distributions, features = [], []
    for model in models:
        states = []
        hook = model.output[0].register_forward_hook(lambda m, args, z: states.append(z.flatten(0, 1)))
        try:
            paired = sparse(model, reference, withheld).flatten(0, 1)
            unseen = sparse(model, ref[None], visible[None])[0]
        finally:
            hook.remove()
        distributions.append(torch.cat([paired, unseen]))
        features.append(torch.cat(states))
    return torch.stack(distributions).double().mean(0).numpy(), torch.cat(features, 1).double().numpy()


def coefficients(gram, errors, size=128):
    """Reuse the same eigendecomposition for separate and rotated marker residuals."""
    centered = _center(errors, size)
    _, axes = np.linalg.eigh(centered.T @ centered)
    weights, _ = fit(gram, np.column_stack((errors, errors @ axes)), size)
    separate, rotated = np.hsplit(weights, 2)
    return separate, rotated @ axes.T


def _normalize(hidden):
    blocks = []
    for block in np.hsplit(hidden, 2):
        centered = block-block[:128].mean(0)
        norm = np.sqrt(np.square(centered[:128]).sum(1).mean())
        blocks.append(centered / max(norm, 1.e-10))
    return np.column_stack(blocks)


def _similarity(left, right):
    # Avoid constructing the three-dimensional array of pairwise feature differences.
    distance = np.square(left).sum(1)[:, None] + np.square(right).sum(1) - 2*(left @ right.T)
    return np.exp(-distance.clip(0.)/4.)


def calibrate(rows):
    """Pool only calibration errors. Query cells never supply a hidden measurement."""
    if len(rows) < 2:
        raise ValueError('Require at least two people in the laboratory')
    blocks = []
    for x, h, p, y in rows:
        n = len(x)
        if (n < 130 or x.shape != (n, 18) or h.shape != (n, 384) or p.shape != (n, 6)
                or y.shape != (128, 6) or not np.isfinite(x).all() or not np.isfinite(h).all()
                or not (p.min() >= 0 and p.max() <= 1)):
            raise ValueError('Expected visible features, hidden states, ranks and 128 labels')
        blocks.append((x, _normalize(h), p, percentile(y)-p[:128]))
    ref, latent, prior, errors = [np.vstack([v[:128] for v in column])
                                  for column in zip(*blocks, strict=True)]
    gram = _kernel(ref, prior, ref, prior)
    profile, _ = fit(gram, errors)
    independent, joint = coefficients(.5*(gram+_similarity(latent, latent)), errors)
    forecasts = dict(rank_profile=[], latent_independent=[], latent_joint=[])
    for x, h, p, _ in blocks:
        visible = _kernel(x[128:], p[128:], ref, prior)
        mixed = .5*(visible+_similarity(h[128:], latent))
        changes = visible @ profile, mixed @ independent, mixed @ joint
        for output, delta in zip(forecasts.values(), changes, strict=True):
            raw = p[128:]+delta
            output.append((raw-raw.mean(0)+.5).clip(0, 1))
    return forecasts
