import numpy as np
from scripts import live1134_score as score


def test_repeated_coordinates_and_missing_repeats_rejected():
    rows = dict(field=np.repeat('Raw_CTRL_R1', 5), group=np.zeros(5), clock=np.arange(7, 12))
    with np.testing.assert_raises(ValueError):
        score.roster(rows, 'Turku')


def test_best_pair_can_beat_both_individuals():
    y = np.array([[0.], [1.]])
    predictors = np.array([[[1., -1., .3]], [[0., 2., .7]]])
    field = np.array(['a', 'b'])
    group = np.array([0, 1])
    out, names = score.field_loss(y, predictors, ['old_model', 'old_linear', 'collective_model'],
                                  field, group, 'Colorado')
    assert names == ['old_model', 'old_linear', 'collective_model', 'old_model+old_linear']
    np.testing.assert_allclose(out[:, -1], 0)
    np.testing.assert_allclose(out[:, -2], .09)
