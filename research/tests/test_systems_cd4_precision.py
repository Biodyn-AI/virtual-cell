import torch
from scripts import systems_cd4_precision as m


def direct(x,t,w):
    # Explicit common and per-person coefficients. No block elimination here.
    count,n,width = x.shape
    a = x.new_zeros(count,n,(count+1)*width)
    a[:,:,:width] = x
    for i in range(count):
        a[i,:,(i+1)*width:(i+2)*width] = x[i]
    a = a.flatten(0,1)
    penalty = x.new_tensor([2.]*width+[8.]*(width*count)).diag()
    design = a.T*w.flatten()
    fit = torch.linalg.solve(design@a+penalty,design@t.flatten(0,1))
    return (a@fit).reshape_as(t)


def test_weighted_solution_and_deleting_each_observation():
    torch.manual_seed(27)
    x = torch.randn(3,8,4,dtype=torch.float64)
    x[:,:,0] = 1.
    t = torch.randn(3,8,6,dtype=x.dtype)
    w = torch.rand(3,8,1,dtype=x.dtype)+.1
    beta,h = m.regress(x,t,w,True)
    torch.testing.assert_close(x@beta,direct(x,t,w))
    residual = (t-x@beta)/(1.-h)
    for i in range(3):
        for j in range(8):
            reduced = w.clone()
            reduced[i,j] = 0.
            refit = direct(x,t,reduced)
            torch.testing.assert_close(residual[i,j],t[i,j]-refit[i,j])


def test_reordering_references_query_padding_and_gradients():
    torch.manual_seed(6)
    model = m.Precision().double()
    z = torch.randn(4,44,30,dtype=torch.double)
    y = torch.randint(0,7,(4,24)).double()
    y[0] = 0
    ix = torch.randperm(24)
    padded = torch.cat([z[:,ix],z[:,24:],z.new_zeros(4,13,30)],1)
    before,w = model(z,y,'full')
    after,shuffled = model(padded,y[:,ix],'full')
    torch.testing.assert_close(before,after[:,:20])
    torch.testing.assert_close(w[:,ix],shuffled)
    torch.testing.assert_close(w.mean(1),torch.ones_like(w.mean(1)))
    assert (w>0).all()
    before.square().mean().backward()
    assert all(v.grad is not None and v.grad.isfinite().all() for v in model.parameters())


def test_rank_only_preserves_ties_and_uniform_disables_reweighting():
    model = m.Precision()
    z = torch.randn(3,26,30)
    y = torch.randint(0,5,(3,15)).float()
    a,_ = model(z,y,'rank_only')
    b,_ = model(z,1.+2*y,'rank_only')
    torch.testing.assert_close(a,b)
    for key in ['uniform','no_error']:
        pred,w = model(z,y,key)
        assert pred.isfinite().all() and (w==1.).all()
        if key=='no_error':
            assert (pred[:,:,2]==0.).all()
