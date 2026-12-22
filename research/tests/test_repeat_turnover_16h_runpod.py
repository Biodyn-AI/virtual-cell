import numpy as np
import pytest

from repeat_turnover_16h_runpod import compare_kumo


def test_native_controls_compare_every_quantile_and_reject_swapped_proteins():
    q = np.tile(np.linspace(0, 1, 999, dtype=np.float32), (3, 1))
    expected = dict(quantiles=q, values=np.column_stack([q[:, 499], q.mean(axis=1)]),
                    ids=np.array(['a', 'b', 'c']), train_ids=np.array(['t']), names=np.array(['median', 'mean']))
    assert compare_kumo(expected, expected)['quantiles'] == 2997
    with pytest.raises(AssertionError):
        compare_kumo(expected, dict(expected, ids=expected['ids'][::-1]))
    changed = q.copy()
    changed[1, 334] += 0.0002
    with pytest.raises(AssertionError):
        compare_kumo(expected, dict(expected, quantiles=changed))
