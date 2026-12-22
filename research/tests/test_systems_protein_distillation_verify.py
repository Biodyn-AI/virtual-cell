"""Independent checks for alternative teacher reconstruction and joint inference."""
import numpy as np
from scripts import systems_protein_distillation as model
from scripts import systems_protein_distillation_verify as review


def test_teacher_enumeration():
    rng = np.random.default_rng(952)
    x = rng.normal(size=(4,9,23))
    g = x.transpose(0,2,1)@x
    for mode in ('joint','equal','single'):
        observed = model.winners(g,mode)
        expected = review.enumerate_best(g,mode)
        np.testing.assert_array_equal(observed,expected)
    assert model.NAMES==review.NAMES


def test_direct_joint_fit_and_cyclic_displacement():
    rng = np.random.default_rng(221)
    center = np.eye(310)[0]
    basis = rng.normal(scale=.001,size=(3,16,310))
    first,second = [],[]
    for person in range(3):
        x,q = rng.poisson(.7,(128,5)),rng.poisson(1,(138+person,5))
        y,p = rng.poisson(.3,(128,6)),rng.random((128,6))
        r,t = model.design(x,q)
        e = model.residual(y,p)
        paired = review.visible(x,q,y,p)
        for actual,check in zip((r,t,e),paired,strict=True):
            np.testing.assert_allclose(actual,check,rtol=0.,atol=1.e-13)
        bank = rng.random((310,len(q),6))
        first.append(model.moments(bank,center,basis,r,t,e))
        second.append(review.constraints(bank,center,basis,*paired))
    for a,b in zip(model.predict(first),review.forecasts(second),strict=True):
        for left,right in zip(a,b,strict=True):
            np.testing.assert_allclose(left,right,atol=2.e-12,rtol=0.)
