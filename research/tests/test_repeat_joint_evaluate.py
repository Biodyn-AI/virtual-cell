import numpy as np
import pytest
import torch

from scripts import repeat_joint_evaluate as evaluate
from scripts.repeat_surface_score import loss_table


def test_loss_is_per_draw_then_per_person():
    rng = np.random.default_rng(77)
    y = rng.integers(10, size=(5, 6))
    cdf = np.sort(rng.random((4, 3, 5, 6, 64)), axis=-1)
    expected = [np.mean([loss_table(a, y)[j] for a in cdf]) for j in range(3)]
    scores = np.mean([evaluate.errors(v, y) for v in cdf], axis=0)
    np.testing.assert_allclose(scores.mean(1), expected, atol=1e-12)
    assert np.all(scores.mean(1) > loss_table(cdf.mean(0), y)[:3])
    with pytest.raises(ValueError):
        evaluate.errors(cdf[0], y[:, :5])


def test_seven_visible_features_are_the_only_query_inputs():
    class Spy:
        def __call__(self, ref, query):
            assert ref.shape == (1, 16, 13)
            assert query.shape == (1, 768, 7)
            return torch.zeros(1, 768, 6, 64)
    models = {k: Spy() for k in evaluate.NETS}
    sample = {k: np.ones(s, dtype=np.int32) for k, s in (
        ('x', (16, 7)), ('y', (16, 6)), ('query', (768, 7)))}
    field = evaluate.forecasts(models, sample)
    assert list(field) == list(evaluate.METHODS)
    assert field['joint'].shape == (768, 6, 64)
    with pytest.raises(ValueError):
        evaluate.forecasts(models, {**sample, 'query': np.ones((768, 8))})


def test_new_nominee_compared_by_name_without_extra_reference_columns():
    field = np.arange(12, dtype=float).reshape(4, 3) + 10.
    marker = np.repeat(field[:, :, None], 6, axis=2)
    old = {'donors': list('abcd'), 'scores': field.tolist()}
    names = ['other', 'anchored', 'older']
    extra = np.repeat(marker[:, :1], len(evaluate.METHODS), axis=1)
    extra[:, evaluate.METHODS.index('anchored')] = marker[:, 1]
    extra[:, evaluate.METHODS.index('joint')] *= .8
    summary = evaluate.summarize(old, names, list('abcd'), extra, draws=128)
    assert summary['field']['winner'] == 'other'
    assert summary['field']['percent'] == pytest.approx(20)
    assert summary['margins']['percent'] == pytest.approx(20)
    assert summary['anchored']['winner'] == 'anchored'
    with pytest.raises(ValueError):
        evaluate.summarize(old, names, list('abdc'), extra, draws=128)
    with pytest.raises(AssertionError):
        evaluate.summarize(old, names, list('abcd'), extra * .95, draws=128)
