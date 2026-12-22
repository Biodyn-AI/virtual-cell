import numpy as np
import pytest

from scripts import repeat_five_complement as model
from scripts import repeat_five_transfer_gate as gate
from scripts.repeat_five_smooth import split


def curves(rng,k,n):
    return rng.dirichlet(np.ones(65),size=(2,k,n,6)).cumsum(-1)[...,:64]


def test_order_omits_every_outer_label():
    rng=np.random.default_rng(16)
    y=rng.integers(30,size=(2,128,6)).astype(float)
    order=split(2)
    people=np.arange(2)[:,None]
    expected=np.concatenate([y[people,order[k]] for k in (0,1,3)],axis=1)
    y[people,order[2]]=np.nan
    np.testing.assert_array_equal(model.calibration(y,order,2),expected)
    with pytest.raises(ValueError):
        model.calibration(y,order,1)
    order[2]=order[0]
    with pytest.raises(ValueError):
        model.calibration(y,order,2)


def test_same_reference_and_exactly_one_substitution():
    rng=np.random.default_rng(43)
    p,q=curves(rng,4,96),curves(rng,4,32)
    new,outer=curves(rng,6,96),curves(rng,6,32)
    y=rng.integers(25,size=(2,96,6))
    original=gate.predict(q,gate.fit(p,y)[0])[:,-1]
    new[:,0]=p[:,1]
    outer[:,0]=q[:,1]
    target=gate.predict(q,gate.fit(p,y)[0])
    actual,coeffs,error=model.combine(p,q,y,new,outer,original)
    assert error<1.e-9 and len(coeffs)==6 and actual.shape==(2,8,32,6,64)
    np.testing.assert_array_equal(actual[:,[0,1,7]],target[:,[1,2,7]])
    # Replacing the second input leaves all three other inputs unchanged.
    a,b=p.copy(),q.copy()
    a[:,1]=new[:,4]
    b[:,1]=outer[:,4]
    np.testing.assert_array_equal(actual[:,5],gate.predict(b,gate.fit(a,y)[0])[:,-1])
    with pytest.raises(AssertionError):
        model.combine(p,q,y,new,outer,original+.0001)


def test_check_joint_reconstruction_before_changing_inputs():
    rng=np.random.default_rng(44)
    p,q=curves(rng,4,96),curves(rng,4,32)
    y=rng.integers(22,size=(2,96,6))
    expected=gate.predict(q,gate.fit(p,y)[0])[:,-1]
    np.testing.assert_array_equal(model.recover(p,q,y,expected)[0][:,-1],expected)
    with pytest.raises(AssertionError):
        model.recover(p,q,y,expected[:,::-1])
