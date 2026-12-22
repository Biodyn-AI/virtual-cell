"""999. Same six compounds at every site, all tumors retained."""
import numpy as np
import pytest

from scripts import systems_citrate_kriging_shared as m


def test_filter_by_exact_names_never_pool_pg():
    names = ['pep','glutamine','malate','pg','aspartate','lactate','pyruvate','glutamate']
    valid = np.ones((3,8),bool)
    valid[0,4] = False
    totals = [3,3,3,3,2,3]
    mask = m.select(names,valid,totals)
    np.testing.assert_equal(valid[1:],mask[1:] | np.array([1,0,0,1,0,0,0,0],bool))
    np.testing.assert_equal(mask.sum(1),[5,6,6])
    assert not mask[:,[0,3]].any() and not mask[0,4] and valid[:,[0,3]].all()
    with pytest.raises(ValueError):
        m.select(names,valid,[3]*6)
    with pytest.raises(ValueError):
        m.select(['pyruvate']+names[1:],valid,totals)
    with pytest.raises(ValueError):
        m.select(names[:-1]+['not_glutamate'],valid,totals)
    valid[0] = False
    with pytest.raises(ValueError):
        m.select(names,valid,[2]*6)


def test_controlled_loss_using_only_requested_columns():
    names = list(m.TARGETS)+['pg']
    include = m.select(names,np.ones((3,7),bool),[3]*6)
    scores = np.zeros((3,7,46))
    scores[:,6] = 100000.
    scores[2,0] = 12.
    np.testing.assert_allclose(m.audit.people(np.array([1,1,2]),scores,include,None),np.repeat([[0],[2]],46,axis=1))
