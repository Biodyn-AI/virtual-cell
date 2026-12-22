import numpy as np
import pytest
import torch

from scripts import protein1041_net as net


def dense(basis, precision, errors, shared):
    people, cells, markers, width = basis.shape
    personal = width-shared
    matrix = basis.new_zeros(people,cells,markers,shared+people*personal)
    matrix[:,:,:,:shared] = basis[:,:,:,:shared]
    for i in range(people):
        a = shared+i*personal
        matrix[i,:,:,a:a+personal] = basis[i,:,:,shared:]
    design = matrix.flatten(0,2)
    weighted = (precision@matrix).flatten(0,2)
    fit = torch.linalg.solve(weighted.T@design + torch.eye(design.shape[1]),
                             weighted.T@errors.flatten())
    return torch.cat([fit[:shared].expand(people,-1),fit[shared:].reshape(people,personal)],dim=1)


@pytest.mark.parametrize('shared',[0,3,7])
def test_conditional_solve(shared):
    torch.manual_seed(29)
    design = torch.randn(4,9,6,7,dtype=torch.float64,requires_grad=True)
    b = torch.randn(4,9,6,6,dtype=torch.float64)
    precision = b@b.mT+.2*torch.eye(6)
    errors = torch.randn(4,9,6,dtype=torch.float64)
    expected = dense(design,precision,errors,shared)
    actual = net.posterior(design,precision,errors,shared)
    torch.testing.assert_close(actual,expected,rtol=1.e-10,atol=1.e-12)
    grads = [torch.autograd.grad(x.sum(),design)[0] for x in (expected,actual)]
    torch.testing.assert_close(*grads,rtol=1.e-8,atol=1.e-11)


@pytest.mark.parametrize('mode',net.MODES)
def test_invariance(mode):
    torch.manual_seed(1)
    model = net.Network(mode).eval()
    visible = torch.randn(3,18,25)
    y = torch.randint(0,4,(3,10,6)).float()
    lengths = torch.tensor([6,8,7])
    prediction,start = model(visible,y,lengths)
    order = torch.randperm(10)
    swapped = torch.cat([visible[:,order],visible[:,10:]],dim=1)
    swapped[0,-2:] = 4.
    different,_ = model(swapped.flip(0),y[:,order].flip(0),lengths.flip(0))
    _,_,design,prec = model.parts(visible,y)
    assert torch.linalg.eigvalsh(prec).min()>0
    if mode=='separate':
        assert ((design.abs()>0).sum(2)<=1).all()
        assert torch.equal(prec,torch.diag_embed(prec.diagonal(dim1=-1,dim2=-2)))
    if mode=='unit':
        torch.testing.assert_close(prec,torch.eye(6).expand_as(prec))
    for person,n in enumerate(lengths):
        torch.testing.assert_close(prediction[person,:n],different.flip(0)[person,:n],atol=1.e-6,rtol=1.e-5)
        for out in (start,prediction):
            torch.testing.assert_close(out[person,:n].mean(0),torch.full((6,),.5))
    prediction.square().mean().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_fit_reproducibility():
    bank = net.twin.load()
    a,one = net.fit(bank,5041,'joint',steps=2)
    b,two = net.fit(bank,5041,'joint',steps=2)
    np.testing.assert_array_equal(one,two)
    assert one.shape==(2,2)
    for k,v in a.state_dict().items():
        assert torch.equal(v,b.state_dict()[k])
