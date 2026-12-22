import numpy as np
import pytest
import torch

from scripts import repeat_five_refined_kernel as model
from scripts import repeat_five_transfer_gate as gate
from scripts import repeat_five_complement as previous
from scripts.repeat_five_prototypes import Prototypes
from scripts.repeat_five_tangent import predict


@pytest.mark.parametrize('count',[64,96])
def test_local_features_recover_kernel_and_leave_raw_control_unchanged(count):
    torch.manual_seed(9)
    x=torch.randint(18,(2,count+32,5)).double()
    y=torch.randint(14,(2,count,6)).double()
    nets=[Prototypes().eval().double() for _ in range(2)]
    with torch.no_grad():
        encoded=torch.cat([gate._source(net,x,y)[1] for net in nets],2).numpy()
        expected,_=predict(x.numpy(),encoded,y.numpy())
    actual,error=model.forecast(nets,x,y)
    assert error<1.e-9
    np.testing.assert_array_equal(actual,expected)
    alternate,_=model.forecast(nets[::-1],x,y)
    np.testing.assert_array_equal(actual[:,1],alternate[:,1])
    with pytest.raises(ValueError):
        model.forecast(nets[:1],x,y)


def test_refit_keeps_original_raw_control_and_returns_the_new_direct_prediction():
    rng=np.random.default_rng(16)
    def curves(k,n):
        return rng.dirichlet(np.ones(65),size=(2,k,n,6)).cumsum(-1)[...,:64]
    a,b=curves(4,96),curves(4,32)
    y=rng.integers(30,size=(2,96,6))
    original=gate.predict(b,gate.fit(a,y)[0])[:,-1]
    inner,outer=curves(6,96),curves(6,32)
    plain,_,_=previous.combine(a,b,y,inner,outer,original)
    estimates,weights,gap=model.refit(a,b,y,inner,outer,original,plain[:,2])
    np.testing.assert_array_equal(estimates[:,0],outer[:,0])
    np.testing.assert_array_equal(estimates[:,1:],plain[:,[0,1,3,4,5,6,7]])
    assert len(weights)==6 and gap<1.e-9
    with pytest.raises(AssertionError):
        model.refit(a,b,y,inner,outer,original,plain[:,3])
