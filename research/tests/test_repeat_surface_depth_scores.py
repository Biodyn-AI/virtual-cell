import numpy as np
import pytest

from scripts.repeat_surface_confirmation import NOMINEE, order, ordered_loss
from scripts.repeat_surface_depth_scores import DEPTH, rearrange, summarize, bank
from scripts.repeat_surface_score import WIDTHS


def test_swap_nominee_changes_pair_membership_and_site_statistics():
    labels = ['a', 'b', NOMINEE, 'c', DEPTH]
    rng = np.random.default_rng(42)
    values = np.sort(rng.random((5, 6, 7, len(WIDTHS))), axis=-1)
    y = rng.integers(10, size=(6, 7))
    names, previous = rearrange(labels, values, NOMINEE)
    assert names == ['a','b','c',DEPTH,NOMINEE]
    np.testing.assert_array_equal(previous, values[[0,1,3,4,2]])
    methods = order(names)
    assert all(NOMINEE not in k for k in methods[:-1])
    assert 'a+' + DEPTH in methods
    scores = ordered_loss(previous, y)
    summary = summarize(np.stack([scores, scores, scores]), methods, draws=20)
    assert summary['seed'] == 209 and summary['competitors'] == 10
    assert summary['serial_alpha'] == .05/(209*210)
    assert summary['loss'] == pytest.approx(scores[-1])
    with pytest.raises(ValueError):
        rearrange(['a','a',NOMINEE], values[:3], NOMINEE)


def test_bank_rejects_misaligned_inputs_and_nonmonotone_forecast(tmp_path):
    ids = np.arange(768)
    path = tmp_path/'s.npz'
    cdf = np.zeros((3, 768, 7, len(WIDTHS)), dtype='f')
    np.savez(path, ids=ids, names=['adapted','shared_only',DEPTH], cdf=cdf, source='ok')
    np.testing.assert_array_equal(bank(path, ids, 'ok'), cdf)
    with pytest.raises(ValueError):
        bank(path, ids[::-1], 'ok')
    with pytest.raises(ValueError):
        bank(path, ids, 'wrong')
    cdf[0, 0, 1, 0] = 1.
    np.savez(path, ids=ids, names=['adapted','shared_only',DEPTH], cdf=cdf, source='ok')
    with pytest.raises(ValueError):
        bank(path, ids, 'ok')
