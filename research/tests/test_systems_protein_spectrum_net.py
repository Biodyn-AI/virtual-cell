"""Known-answer and exclusion checks for the study 1013 neural prior."""
import numpy as np
import torch

from scripts import systems_protein_spectrum_net as spectrum


def test_characteristic_function_and_axis_control():
    x = torch.linspace(-.5,.5,72).reshape(2,6,6)
    for mode in ('joint','axis'):
        w = spectrum.frequencies(mode)
        for block,k in zip(w.chunk(4,dim=1),(.5,1,2,3),strict=True):
            torch.testing.assert_close(block.T@block,torch.eye(6)*(np.pi*k)**2)
        actual = spectrum.encode(x,w)
        expected = np.exp(1j*(x.double().numpy()@w.double().numpy()))
        np.testing.assert_allclose(actual.numpy(),np.concatenate([expected.imag,expected.real],2),atol=9e-7)
    assert not torch.equal(spectrum.frequencies('axis'),spectrum.frequencies('joint'))


def test_reference_rotation_does_not_change_other_moments():
    ranks = torch.arange(24.).reshape(1,4,6)/24-.5
    x = spectrum.displace(ranks)
    for j in range(6):
        torch.testing.assert_close(x[:,:,j],ranks[:,:,j].roll(j+1,1))
    torch.testing.assert_close(x.sort(1).values,ranks)


def test_targets_separate_from_inputs_and_padding_ignored():
    torch.manual_seed(1013)
    z = torch.randn(4,160,25)
    y = torch.randint(0,8,(4,128,6)).float()
    lengths = torch.tensor([23,28,21,32])
    for mode in spectrum.MODES:
        net = spectrum.Network(mode)
        r,initial,w = net(z,y,lengths)
        assert r.shape==initial.shape==(4,32,6) and w.shape==(4,32,48)
        for i,k in enumerate(lengths):
            torch.testing.assert_close(r[i,:k].mean(0),torch.full((6,),.5))
            z[i,128+k:] += 1.
        changed,_,_ = net(z,y,lengths)
        for i,k in enumerate(lengths):
            torch.testing.assert_close(changed[i,:k],r[i,:k])
        cycle,_,_ = net(z,y,lengths,cycle=True)
        assert torch.equal(cycle,changed)==(mode=='none')


def test_train_objective_and_ablations():
    rng = np.random.default_rng(99)
    x = rng.poisson(1,size=(6,768,5)).astype('float32')
    y = rng.poisson(2,size=(6,768,6)).astype('float32')
    for mode in spectrum.MODES:
        torch.manual_seed(1013)
        net = spectrum.Network(mode)
        loss = spectrum.step(net,x,y,np.random.default_rng(2))
        assert loss.shape==(3,) and loss[0]>0 and loss[1]>0
        assert bool(loss[2]>0)==(mode in ('joint','axis'))
        loss.sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters())
        assert bool(net.wave.weight.grad.abs().sum()>0)==(mode in ('joint','axis'))
