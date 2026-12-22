from types import SimpleNamespace
import numpy as np
import pytest

from scripts.systems_cell_bridge import translate


def test_capacity_trajectories_require_correct_clock_and_gene_order():
    def capacity(profile, alternative='mean'):
        return np.array([2.**profile['B'], 1.])
    model = SimpleNamespace(symbols={'B','C'}, reaction_ids=('R1','R2'), capacity_folds=capacity)
    curve = dict(minutes=np.array([0,5]), genes=np.array(['B','A']),
                 protein=np.array([[0.,0.], [1.,-2.]]))
    arrays, stats = translate(model, curve)
    np.testing.assert_array_equal(arrays['mean'], [[1.,1.],[2.,1.]])
    assert stats['matched'] == 1
    assert stats['changed'] == [0,1]
    with pytest.raises(ValueError):
        translate(model,dict(curve,genes=np.array(['A','A'])))
    with pytest.raises(ValueError):
        translate(model,dict(curve,minutes=np.array([5,0])))
    with pytest.raises(ValueError):
        translate(model,dict(curve,protein=np.ones((2,2))))
