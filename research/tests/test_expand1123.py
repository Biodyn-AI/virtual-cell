import numpy as np
import pytest

from scripts.expand1123 import augment
from scripts.learn1113 import correlation_prior


def test_new_programs_are_equal_weight_even_when_strata_counts_differ():
    a, b = np.eye(4)[:1], np.eye(4)[1:2]
    base = {'latent': np.eye(4), 'new_assay': correlation_prior(a) + np.eye(4)}
    out = augment(base, {'A': [a, a, a], 'B': [b]})
    assert list(out)[:2] == list(base)
    assert len(base) == 2
    np.testing.assert_allclose(out['A'], correlation_prior(a) + np.eye(4))
    np.testing.assert_allclose(out['pooled_new'],
                               (2*correlation_prior(a) + correlation_prior(b))/3 + .5*np.eye(4))
    with pytest.raises(ValueError):
        augment(base, {'latent': [a]})
