import numpy as np
import pytest

from scripts import repeat_panel_kernel_score as score


def test_new_field_reselects_winner_and_rejects_reordering():
    keys = ['a', 'b', 'c']
    row = dict(donors=keys, scores=np.ones((3, 248)))
    older = dict(donors=keys, scores=[[.4], [.5], [.6]])
    names = [*score.INDIVIDUALS[:-1], *(str(i) for i in range(234)), 'kernel']
    stats = score.assess([('old', ['winner'], older)], names, row, draws=64)
    assert stats['field']['rival_loss'] == stats['previous']['rival_loss'] == .5
    assert len(stats) == 15
    with pytest.raises(ValueError):
        score.assess([('old', ['winner'], older)], names, dict(row, donors=keys[::-1]))
