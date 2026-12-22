"""One reselected-field-free contrast per fixed historical entry."""
import numpy as np
from scripts.trajectory1061_flat import versus_flat


def test_equal_assay_weights_and_deletions():
    totals = np.array([[[1.,2.,3.],[.5,1.,1.5]],[[1.,2.,3.],[2.,4.,6.]]])
    counts = np.array([[2,1],[1,2]])
    records = versus_flat(totals,counts,['q','flat','large'],1)
    assert set(records)=={'q','large'}
    np.testing.assert_allclose(records['q']['loss'],.75)
    np.testing.assert_allclose(records['q']['gain_pct'],50.)
    np.testing.assert_allclose(records['large']['gain_pct'],-50.)
    np.testing.assert_allclose(records['q']['omissions'],[.75,.75])
