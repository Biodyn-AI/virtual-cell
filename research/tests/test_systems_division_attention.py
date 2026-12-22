import numpy as np
import torch

from scripts import systems_division_attention as m


def test_attention_matches_explicit_pairs_and_excludes_focal_value():
    rng = np.random.default_rng(515)
    q,k,v = [torch.tensor(rng.normal(size=(8,8))) for _ in range(3)]
    group = torch.tensor([2,0,1,1,0,1,2,1])
    q,k = q.exp(),k.exp()
    got = m.attend(q,k,v,group,3)
    for i in range(len(group)):
        j = (group==group[i]) & (torch.arange(len(group))!=i)
        w = k[j]@q[i]
        torch.testing.assert_close(got[i],(w@v[j])/w.sum())
    v[3] = 100.
    torch.testing.assert_close(m.attend(q,k,v,group,3)[3],got[3])


def test_singleton_and_gradient():
    q,k,v = [torch.ones(3,8,requires_grad=True) for _ in range(3)]
    out = m.attend(q,k,v,torch.tensor([0,1,1]),2)
    torch.testing.assert_close(out[0],torch.zeros(8))
    out.sum().backward()
    for x in (q,k,v):
        assert torch.isfinite(x.grad).all()


def test_zero_initial_residual_and_independence_across_images():
    torch.manual_seed(55)
    net = m.Model()
    frames = torch.tensor([0,1,0,1,1])
    feat = torch.randn(5,16,7)
    static = torch.randn(5,16)
    offset = torch.randn(5)
    def forward():
        return net(feat,static,offset,frames,2,'joint')
    torch.testing.assert_close(forward(),offset)
    with torch.no_grad():
        net.readout.weight.fill_(1)
        before = forward()
        feat[frames==1] += 1
        static[frames==1] += 1
        after = forward()
        torch.testing.assert_close(before[frames==0],after[frames==0])
        assert not torch.equal(before[frames==1],after[frames==1])


def test_train_test_partition_and_early_training():
    h = np.repeat(np.arange(24,72,2),3)
    f = np.tile([7,3,7],24)
    full,early,test = m.partition(f,h)
    for block,low,high in [(full,24,46),(early,24,34),(test,48,70)]:
        ix = np.concatenate(block)
        np.testing.assert_equal(np.sort(ix),np.flatnonzero((h>=low)&(h<=high)))
        for j in block:
            assert len(set(h[j]))==len(set(f[j]))==1
    assert h[np.concatenate(full)].max()+2<=h[np.concatenate(test)].min()
