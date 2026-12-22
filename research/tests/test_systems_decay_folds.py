"""An unseen gene must be hidden across every receiving laboratory."""
import numpy as np
import pytest
from scripts import systems_decay_folds as f


def test_all_studies_at_a_gene_disappear_together():
    chromosomes = np.array(['1','2','3','4','X','Y',''])
    y = np.arange(28.).reshape(7,4)+10.
    y[0,2] = np.nan
    test = y.copy()
    groups,train = f.partition(chromosomes,y)
    np.testing.assert_equal(groups,[1,2,3,0,3,0,0])
    for i,visible in enumerate(train):
        assert np.isnan(visible[groups==i]).all()
        np.testing.assert_allclose(visible[groups!=i],np.log2(y[groups!=i]))
    np.testing.assert_equal(y,test)
    changed = y.copy()
    changed[groups==0] = np.nan
    np.testing.assert_equal(f.partition(chromosomes,changed)[1][0],train[0])


def test_fail_closed():
    chrom = np.array(['1','2','3','4','X'])
    y = np.ones((5,4))
    with pytest.raises(ValueError):
        f.partition(chrom,y[:4])
    with pytest.raises(ValueError):
        f.partition(chrom,y[:,:2])
    with pytest.raises(ValueError):
        f.partition(chrom[:3],y[:3])
    for v in (0,-1.,np.inf):
        y[1,2] = v
        with pytest.raises(ValueError):
            f.partition(chrom,y)
