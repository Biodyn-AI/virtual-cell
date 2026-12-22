"""Numerical audit of the state-dependent rank errors."""
import numpy as np
from scripts import systems_protein_specialists as model
from scripts import systems_protein_specialists_verify as review


def test_independent_associations_and_columns():
    gen = np.random.default_rng(888)
    x,y = gen.poisson(.4,(128,5)),gen.integers(0,7,(128,6))
    y[:,2] = 0
    p = gen.uniform(size=y.shape)
    audit = review.associations(x,y,p)
    np.testing.assert_allclose(audit,model.measure(x,y,p),atol=2e-14,rtol=0.)
    h = gen.normal(size=(310,77,6))
    np.testing.assert_allclose(review.recover(h,audit),model.features(h,audit),atol=2e-14,rtol=0.)


def test_selections_and_direct_solutions():
    gen = np.random.default_rng(555)
    h = gen.normal(size=(4,102,537))
    g = h.transpose(0,2,1)@h
    assert model.NAMES==review.NAMES
    assert all(np.array_equal(a,b) for (_,a,_),b in zip(model.selections(),review.columns(),strict=True))
    np.testing.assert_allclose(review.reestimate(g),model.fit(g),atol=1.e-12,rtol=0.)
