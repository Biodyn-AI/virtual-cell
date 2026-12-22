import numpy as np
from scripts import live1131_score as score


def test_select_each_rival_again_after_unit_deletion():
    field = np.array([[.50, .20, .11], [.05, .20, .11], [.05, .20, .11]])
    row = score.compare(field, ['volatile', 'stable', 'model'], 'model')
    assert np.isclose(row['gain_percent'], 45)
    assert np.isclose(row['min_omission'], -.06)
    assert not row['pass']


def test_repeats_are_not_weighted_by_count_and_loss_is_conditional():
    # The third observation is interrupted. The last field has only one cell.
    y = np.array([[0., 0.], [1., 1.], [np.nan, np.nan], [3., 1.]])
    fields = np.array(['a', 'a', 'a', 'b'])
    group = np.array([0, 0, 0, 0])
    loss = score.group_loss(fields, group, y, np.zeros((4, 2, 1)), 'Turku')
    np.testing.assert_allclose(loss, [[5.5]])
    link = np.array([[1.], [1.], [0.], [1.]])
    loss = score.group_loss(fields, group, link, np.ones((4, 1, 1)), 'Colorado')
    np.testing.assert_allclose(loss, [[1/3], [0.]])
