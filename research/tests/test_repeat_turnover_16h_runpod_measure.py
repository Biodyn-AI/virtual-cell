import numpy as np
import pytest

from repeat_turnover_16h_runpod_measure import exact_native


def test_native_fraction_requires_same_backbone_order_and_intensities():
    original = dict(gene=np.array(['P', 'Q']), old_fraction=np.array([.5, .25]))
    exact_native(original, original)
    with pytest.raises(AssertionError):
        exact_native(original, dict(original, gene=original['gene'][::-1]))
    with pytest.raises(AssertionError):
        exact_native(original, dict(original, old_fraction=np.nextafter(original['old_fraction'], 1.)))
