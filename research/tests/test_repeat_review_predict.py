import numpy as np
import pytest
import torch

from scripts import repeat_review_predict as predictor


def sample():
    values = np.random.default_rng(42).poisson(5, (307, 6))
    values[-1] = 0
    return dict(x=values[:128], y=values[128:256], query=values[256:], ids=np.arange(128, 179),
                reference_ids=np.arange(128), inputs=np.array(predictor.INPUTS),
                targets=np.array(predictor.TARGETS))


@pytest.fixture(scope='module')
def models():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8)
        return predictor.networks()


def test_exclusion_and_exact_budget(models):
    packet = sample()
    output = predictor.predict(models, packet)
    np.testing.assert_array_equal(output['ids'], packet['ids'][:-1])
    np.testing.assert_array_equal(output['excluded_ids'], packet['ids'][-1:])
    for name in ('predictions', 'tail_scores', 'review_weights'):
        assert output[name].shape == (50, 6)
        assert 0. <= output[name].min() <= output[name].max() <= 1.
    np.testing.assert_allclose(output['tail_scores'].mean(0), .1)
    np.testing.assert_allclose(output['review_weights'].sum(0), 5.)
    assert output['markers'].tolist() == list(predictor.TARGETS)


def test_swapping_whole_folds_and_reordering_queries(models):
    packet = sample()
    original = predictor.predict(models, packet)
    for k in ('x', 'y', 'query', 'ids', 'reference_ids'):
        packet[k] = packet[k][::-1].copy()
    new = predictor.predict(models, packet)
    for field in ('predictions', 'tail_scores'):
        np.testing.assert_allclose(new[field][::-1], original[field], rtol=0., atol=2.e-6)


@pytest.mark.parametrize('bad', [
    {'query':np.zeros((51, 6), int)}, {'x':np.ones((16, 6), int)}, {'ids':np.arange(51)},
    {'targets':np.asarray(predictor.INPUTS)}, {'x':np.ones((128, 6))}, {'extra':np.zeros(1)},
    {'y':np.full((128, 6), -1)}, {'ids':np.ones(51, int)}])
def test_bad_inputs_rejected(bad):
    with pytest.raises(ValueError):
        predictor.predict({}, dict(sample(), **bad))


def test_changed_checkpoint_rejected_before_loading(tmp_path):
    (tmp_path/'weights.pt').write_bytes(b'invalid')
    (tmp_path/'weights.sha256').write_text('0'*64)
    with pytest.raises(ValueError, match='checksum'):
        predictor.load(tmp_path)
