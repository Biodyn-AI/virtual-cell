import numpy as np
import pytest
import torch

from scripts import repeat_midpoint_predict as predictor


def sample():
    values = np.random.default_rng(42).poisson(5, (65, 6))
    values[-1] = 0
    return dict(x=values[:16], y=values[16:32], query=values[32:], ids=np.arange(32, 65),
                reference_ids=np.arange(16), inputs=np.array(predictor.INPUTS),
                targets=np.array(predictor.TARGETS))


@pytest.fixture(scope='module')
def models():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8)
        return predictor.networks()


def test_outputs_match_query_ids_and_handle_zero_total(models):
    packet = sample()
    output = predictor.predict(models, packet)
    np.testing.assert_array_equal(output['ids'], packet['ids'][:-1])
    np.testing.assert_array_equal(output['excluded_ids'], packet['ids'][-1:])
    assert output['predictions'].shape == (32, 6)
    assert 0. <= output['predictions'].min() <= output['predictions'].max() <= 1.
    assert output['markers'].tolist() == list(predictor.TARGETS)


def test_reference_and_query_reordering(models):
    packet = sample()
    original = predictor.predict(models, packet)['predictions']
    for k in ('x', 'y', 'query', 'ids', 'reference_ids'):
        packet[k] = packet[k][::-1].copy()
    new = predictor.predict(models, packet)['predictions']
    np.testing.assert_allclose(new[::-1], original, rtol=0., atol=2.e-6)


@pytest.mark.parametrize('bad', [
    {'query':np.zeros((33, 6), int)}, {'x':np.ones((17, 6), int)}, {'ids':np.arange(33)},
    {'targets':np.asarray(predictor.INPUTS)}, {'x':np.ones((16, 6))}, {'extra':np.zeros(1)},
    {'y':np.full((16, 6), -1)}, {'ids':np.ones(33, int)}])
def test_bad_inputs_rejected(bad):
    with pytest.raises(ValueError):
        predictor.predict({}, dict(sample(), **bad))


def test_changed_checkpoint_rejected_before_loading(tmp_path):
    (tmp_path/'weights.pt').write_bytes(b'invalid')
    (tmp_path/'weights.sha256').write_text('0'*64)
    with pytest.raises(ValueError, match='checksum'):
        predictor.load(tmp_path)
