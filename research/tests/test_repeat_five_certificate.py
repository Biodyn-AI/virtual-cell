import numpy as np
import pytest

from scripts.repeat_five_certificate import witness,required,unique_pairs,quarter_gram,upper


def test_percentile_boundary_is_inclusive():
    assert required(16384)==411
    z=np.r_[-np.ones(205),np.ones(16384-205)]
    assert np.quantile(z,.0125)>0
    z[205]=0.
    assert np.quantile(z,.0125)<=0


def test_different_labs_can_make_simultaneous_gain_impossible():
    a,b=np.diag([1.,4.]),np.diag([4.,1.])
    coeff,w,value=witness(a,b)
    assert coeff==.5 and np.allclose(w,.5)
    assert abs(value-(-25.+1.e-7))<1.e-11
    assert witness(a,a) is None
    assert witness(np.eye(2),np.eye(2)) is None


def test_quarter_reconstruction_with_correlations():
    # r1=(1,1), r2=(0,2), r3=(-1,0).
    vectors=np.array([[1.,1.],[0.,2.],[-1.,0.]])
    i,j=np.triu_indices(3,1)
    quarters=((.25*vectors[i]+.75*vectors[j])**2).sum(1)
    assert np.allclose(quarter_gram((vectors*vectors).sum(1),quarters),vectors@vectors.T)


def test_disjoint_indices_and_weights():
    assert unique_pairs([(2,3),(4,1)],5)
    for indices in [[(3,3),(3,4)],[(1,3),(4,3)],[(0,5)]]:
        with pytest.raises(ValueError):
            unique_pairs(indices,5)
    with pytest.raises(ValueError):
        upper(np.eye(2),np.array([.5,.51]),0.)


def test_upper_uses_curvature_margin_and_unoptimized_tangent():
    assert upper(np.eye(2),np.array([0.,1.]),0.)>100.
    assert upper(np.eye(2),np.array([.5,.5]),-.1)>69.9999
