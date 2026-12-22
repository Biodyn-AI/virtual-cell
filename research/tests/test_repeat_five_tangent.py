"""Small independent checks on the closed-form distribution predictor."""
import numpy as np
import pytest

from scripts.repeat_five_tangent import kernel, predict, solve
from scripts.repeat_five_gating import valid


def test_known_tangent_values_and_psd():
    rows = np.array([[1.,0.], [0.,1.], [-1.,0.]])
    gram = kernel(rows,rows)
    angle = np.arccos(1/np.pi)
    expected = (np.sin(angle)+2*(np.pi-angle)/np.pi)/(3*np.pi)
    np.testing.assert_allclose(gram[0],[1.,expected,1/(3*np.pi)],atol=1.e-14)
    assert np.linalg.eigvalsh(gram).min()>0


def test_solution_with_intercept_matches_unconstrained_block_system():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(17,6))
    k = x@x[:13].T
    target = rng.normal(size=(13,9))
    raw,gap = solve(k,target)
    system = np.block([[k[:13]+.75*np.eye(13),np.ones((13,1))],
                       [np.ones((1,13)),np.zeros((1,1))]])
    coef = np.linalg.solve(system,np.vstack((target,np.zeros(9))))
    np.testing.assert_allclose(raw,k[13:]@coef[:-1]+coef[-1],atol=1.e-12)
    assert gap<1.e-11


def fixture():
    rng = np.random.default_rng(557)
    x = rng.integers(0,20,size=(4,13,5)).astype(float)
    features = rng.normal(size=(4,13,64))
    y = rng.integers(0,15,size=(4,8,6)).astype(float)
    return x,features,y


def test_held_probabilities_and_training_order():
    x,z,y=fixture()
    cdf,gap=predict(x,z,y)
    assert valid(cdf) and cdf.shape==(4,6,5,6,64)
    assert gap<1.e-9
    order=[3,0,1,2,7,5,4,6]
    visible=order+list(range(8,13))
    check,_=predict(x[:,visible],z[:,visible],y[:,order])
    # Rolling features uses the original row order by definition.
    np.testing.assert_allclose(cdf[:,:5],check[:,:5],atol=1.e-10,rtol=0.)


def test_constant_reference_is_preserved_and_zero_features_work():
    x,z,y=fixture()
    cdf,gap=predict(x*0,z*0,y*0)
    np.testing.assert_allclose(cdf,1.,atol=1.e-14)
    assert gap<1.e-10


def test_ablations_use_only_the_named_features():
    x,z,y=fixture()
    cdf,_=predict(x,z,y)
    changed,_=predict(x,z[::-1],y)
    np.testing.assert_array_equal(changed[:,1],cdf[:,1])
    assert np.max(abs(changed[:,0]-cdf[:,0]))>1.e-3
    raw,_=predict(x[::-1],z,y)
    np.testing.assert_array_equal(raw[:,2],cdf[:,2])


@pytest.mark.parametrize('which',range(3))
def test_nonfinite_inputs_are_refused(which):
    values=fixture()
    values[which][0,0,0]=np.nan
    with pytest.raises(ValueError):
        predict(*values)
