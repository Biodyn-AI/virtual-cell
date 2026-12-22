"""Only earlier aligned drug-pair grids may supply auxiliary supervision."""
import numpy as np
import pytest
import torch

from scripts import repeat_nci_dose as dose


def sample():
    g = np.random.default_rng(411)
    names = ['a_low','a','a_high','b_low','b','b_high','nci','a_present','b_present']
    return names, g.normal(65,30,(20,len(names))).astype(np.float32), g.normal(50,30,(20,3,3)).astype(np.float32)


def test_swapping_both_agents_transposes_the_surface():
    names, x, _ = sample()
    t = torch.from_numpy(x)
    torch.manual_seed(10)
    model = dose.Surface(names,t,ordered=False).eval()
    alt = t[:, [3,4,5,0,1,2,6,8,7]]
    assert model(t).shape == (20, 3, 3)
    torch.testing.assert_close(model(t), model(alt).transpose(1,2))
    t[0,:6] = torch.tensor([-12,50,130,80,-25,120])
    np.testing.assert_array_equal(dose.references(t[:1],names)[0,:,:,0].numpy(),
                                  [[-12,-25,-12],[40,-25,50],[80,-25,100]])


def test_half_of_loss_on_center_and_none_in_control_auxiliary():
    values = torch.zeros(3,3,3)
    truth = torch.ones_like(values)
    truth[:,1,1] = 3
    assert dose.objective(values,truth,'center').item()==pytest.approx(2.5)
    assert dose.objective(values,truth,'half').item()==pytest.approx(1.5)
    assert dose.objective(values,truth,'ordered').item()==pytest.approx(1.5)
    assert dose.objective(values,truth,'equal').item()==pytest.approx(.5+2/9)
    with pytest.raises(ValueError):
        dose.objective(values,truth,'all')


def test_changing_extra_observations_cannot_change_center_only_fit():
    torch.set_num_threads(1)
    names, x, y = sample()
    changed = y.copy()
    changed[:,0,:] += 90
    def run(mode, target):
        return dose.fit(x,target,x[:5],names,mode,21,epochs=3,batch=10)
    np.testing.assert_array_equal(run('center',y),run('center',changed))
    assert not np.array_equal(run('half',y),run('half',changed))
    assert not np.array_equal(run('half',y),run('ordered',y))
