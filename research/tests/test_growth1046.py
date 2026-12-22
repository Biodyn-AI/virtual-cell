"""Synthetic tests for cross-plate dose attention and the locked comparison."""
import numpy as np
import pandas as pd
import torch
from scripts import growth1046 as model
from scripts import growth1046_verify as audit
from scripts import growth1046_score as score


def sample():
    frame = pd.DataFrame([
        ('C','D','AB',1,2),('E','N','AB',1,2),('A','D','AC',1,3),
        ('A','N','BD',2,4),('A','D','CD',3,4),('A','N','CE',3,5),
        ('A','D','AB',1,2)],columns=['line','date','pair','first','second'])
    frame['dose_a'] = frame['dose_b'] = 1.
    frame['center'] = np.arange(7)
    frame[model.SINGLES] = np.tile([90.,75.,40.,110.,60.,50.],(7,1))
    growth = np.arange(54.).reshape(6,3,3)
    return frame,growth


def test_neighbors_and_swapping_both_agents():
    frame,grid = sample()
    raw = model.graph(frame,grid,np.ones((1,3)))
    np.testing.assert_array_equal(raw['indices'][0,:,0],np.arange(5))
    np.testing.assert_array_equal(raw['indices'][0,:,1:],-1)
    np.testing.assert_array_equal(raw['counts'],np.ones((1,5)))
    frame[['first','second']] = frame[['second','first']].values
    frame[model.SINGLES] = frame[model.SINGLES[3:]+model.SINGLES[:3]].values
    second = model.graph(frame,grid.transpose(0,2,1),np.ones((1,3)))
    for key in raw:
        np.testing.assert_array_equal(raw[key],second[key])


def test_top_eight_ties_and_empty_relations():
    frame,grid = sample()
    many = frame.iloc[[0]*11+[6]].copy()
    many['center'] = np.arange(12)[::-1]
    packet = model.graph(many,grid[[0]*11],np.ones((1,3)))
    np.testing.assert_array_equal(packet['indices'][0,0],np.arange(10,2,-1))
    np.testing.assert_array_equal(packet['counts'],[[11,0,0,0,0]])
    audit.check_graph(many,grid[[0]*11],np.ones((1,3)),packet)


def test_numpy_evaluator_and_mask_specificity():
    torch.manual_seed(47)
    net = model.Attention().double()
    rng = np.random.default_rng(16)
    q = rng.normal(size=(4,model.WIDTH))
    donor = rng.normal(size=(4,5,8,15))
    present = np.arange(8)<rng.integers(0,9,size=(4,5,1))
    present[0] = False
    state = {k:v.detach().numpy() for k,v in net.state_dict().items()}
    def predict(mode):
        return net(torch.from_numpy(q),torch.from_numpy(donor),torch.from_numpy(present),
                   mode).detach().numpy()
    values = {}
    for mode in model.MODES:
        values[mode] = predict(mode)
        ref = audit.forward(q,donor,present,state,mode)
        np.testing.assert_allclose(values[mode],ref,rtol=0.,atol=1.e-12)
        np.testing.assert_allclose(values[mode][0],values['hidden'][0],atol=1.e-15)
    donor[:,:,:,6:10] += 5.
    donor[:,:,:,11:] -= 7.
    for mode in ('hidden','center'):
        np.testing.assert_array_equal(values[mode],predict(mode))
    assert np.max(abs(values['full']-predict('full')))>1.e-6
    donor[:,:,:,10] += 20.
    np.testing.assert_array_equal(values['hidden'],predict('hidden'))


def test_prior_champion_included_and_new_controls_reselected():
    before = np.array([[-.1,-.05],[.02,.04]])
    winners = np.array([[1,2],[0,2]])
    reference = np.array([1.,2.])
    controls = np.array([[.91,.92],[2.5,2.1]])
    mae,ix = score.previous.select(before,winners,reference,controls,4)
    np.testing.assert_allclose(mae,[[.9,.91,.9,.95,.91],[2.,2.,2.,2.,2.1]])
    np.testing.assert_array_equal(ix,[[1,4,1,2,4],[3,3,3,3,5]])


def test_training_visibility_mask_has_finite_gradients():
    torch.manual_seed(80)
    torch.set_num_threads(1)
    net = model.Attention()
    x = torch.randn(24,model.WIDTH)
    donors = torch.randn(24,5,8,15)
    seen = torch.rand(24,5,8)>.7
    seen[0] = False
    net(x,donors,seen).square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
