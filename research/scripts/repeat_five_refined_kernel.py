"""Evaluate protein similarity using the same paired cells as the adapted network."""
import numpy as np
import torch

from scripts import repeat_five_complement as complement
from scripts.repeat_five_local_prototypes import initial
from scripts.repeat_five_tangent import predict
from scripts.repeat_five_transfer_gate import _source

METHODS = ('refined_source', 'refined_shared', 'refined_marker', 'refined_learned',
           'refined_linear', 'refined_pooled', 'refined_rotated', 'refined_joint')


@torch.no_grad()
def forecast(models, x, y):
    """Both feature implementations must agree before fitting the conditional kernel."""
    if (len(models) != 2 or y.size(1) not in (64, 96) or y.shape != (len(x), y.size(1), 6)
            or x.shape != (len(y), y.size(1)+32, 5) or x.dtype != y.dtype
            or x.dtype != torch.float64 or not torch.isfinite(y).all() or y.min() < 0):
        raise ValueError('Require two local encoders and a complete retained block')
    vectors = []
    error = 0.
    for model in models:
        a, b, _, _ = initial(model, x, y)
        features = 4*torch.cat((a, b), dim=2)
        _, replayed, _, gap = _source(model, x, y)
        torch.testing.assert_close(features, replayed, rtol=0., atol=0.)
        vectors.append(features)
        error = max(error, gap)
    estimates, residual = predict(x.numpy(), torch.cat(vectors, dim=2).numpy(), y.numpy())
    return estimates, max(error, residual)


def refit(training, query, labels, inner, outer, original, raw):
    """Retain the existing raw control once and report the new kernel on its own."""
    predictions, weights, gap = complement.combine(training, query, labels, inner, outer, original)
    np.testing.assert_array_equal(predictions[:, complement.METHODS.index('complement_raw')], raw)
    kept = [complement.METHODS.index(name.replace('refined_', 'complement_')) for name in METHODS[1:]]
    return np.concatenate((outer[:, :1], predictions[:, kept]), axis=1), weights, gap
