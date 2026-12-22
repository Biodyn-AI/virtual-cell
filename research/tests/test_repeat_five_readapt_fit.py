import numpy as np
import pytest

from scripts import repeat_five_response_fit as original
from scripts.repeat_five_readapt_fit import fit


def test_simpler_controls_and_full_probability_column():
    rng=np.random.default_rng(42)
    grams={}
    for site in 'ABC':
        p=rng.dirichlet(np.ones(64),(44,9))
        # Include support above 0.25 for every anchor and for their average.
        p[:,0]*=.5
        p[:,0,0]+=.5
        grams[site]=original.moments(p,rng.integers(0,64,9))
    before=original.fit(grams,'C')
    grams['C'][:]=np.nan
    w=fit(grams,'C')
    assert np.isfinite(w).all()
    np.testing.assert_array_equal(w[-1],before[3])
    np.testing.assert_array_equal(w[3],before[-1])
    for i,channel in enumerate([92,93,94,95,96,97,95]):
        cols=set(np.flatnonzero(abs(w[i]).sum((0,1))))
        # The consensus cannot disagree with itself. This inherited feature is identically zero.
        assert not np.any(original.features(p)[91])
        expected=set(range(91))|{channel}
        if i==3:
            expected.update([107,108,109])
        assert cols==expected
    q=original.predict(p,w)
    np.testing.assert_allclose(q.sum(2),1.,atol=2.e-12)
    np.testing.assert_allclose(q[-1],original.predict(p,before)[3],atol=2.e-12)


def test_missing_or_corrupt_training_moments():
    bad=np.full((2,6,117,117),np.nan)
    for training,key in [({'A':bad},'A'),({'A':bad},'B'),({'A':bad},None)]:
        with pytest.raises(ValueError):
            fit(training,key)
